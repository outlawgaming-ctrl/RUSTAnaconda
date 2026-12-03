//! The title's audio hardware set-up (§5 step 11, "the rest, by
//! frequency"). The host has no console audio processor, but the title
//! treats a failed set-up as fatal to engine init (run 47: about 25 init
//! steps skipped, then null writes), so the set-up is served with host
//! memory: heap creation succeeds, and shape-context allocation and heap
//! allocation hand out zeroed blocks. All are counted, since no audio is
//! processed.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::alloc::{alloc_zeroed, Layout};

/// `S_OK`.
const S_OK: u32 = 0;
/// `E_OUTOFMEMORY`.
const E_OUTOFMEMORY: u32 = 0x8007_000e;
/// `E_INVALIDARG`.
const E_INVALIDARG: u32 = 0x8007_0057;

/// Where the shape-context struct keeps its context count (run 47: 350).
const COUNT_AT: usize = 0x10;
/// Where it takes the context buffer, which the title zeroes as count x 64
/// bytes straight after (run 46).
const BUFFER_AT: usize = 0x38;
/// Bytes per shape context.
const CONTEXT_BYTES: usize = 64;

/// `ApuCreateHeap(cached, non_cached)`: nothing to reserve, since nothing
/// allocates from it yet (heap alloc was not reached in run 47).
extern "win64" fn create_heap(cached: u32, non_cached: u32) -> u32 {
    eprintln!("[audio] served without audio: heap of {cached:#x} + {non_cached:#x} bytes");
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    S_OK
}

/// `AcpHalAllocateShapeContexts(contexts)`: a zeroed buffer of count x 64
/// bytes, written at `contexts + 0x38`.
extern "win64" fn allocate_shape_contexts(contexts: *mut u8) -> u32 {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's struct, which is at least 0x40 bytes (run 46).
    let (count, others) = unsafe {
        let words = std::slice::from_raw_parts(contexts.cast::<u32>(), BUFFER_AT / 4);
        let others: Vec<(usize, u32)> = (0..words.len())
            .filter(|&i| i * 4 != COUNT_AT && words[i] != 0)
            .map(|i| (i * 4, words[i]))
            .collect();
        (words[COUNT_AT / 4] as usize, others)
    };
    let Some(buffer) = count
        .max(1)
        .checked_mul(CONTEXT_BYTES)
        .and_then(|bytes| zeroed(bytes, 64))
    else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: as above; the field may be unaligned in principle.
    unsafe {
        contexts
            .add(BUFFER_AT)
            .cast::<u64>()
            .write_unaligned(buffer)
    };
    eprintln!(
        "[audio] served without audio: {count} shape contexts at {buffer:#x}, \
         other struct fields {others:x?}"
    );
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    S_OK
}

/// `ApuAlloc(out, apu_address, bytes, alignment, kind)`: a zeroed block from
/// host memory, written at `out`. The title never checks the result and
/// carves its shape-context parts straight out of the block (run 48).
// shortcut: kind (1 cached, 2 non-cached by size) and the heap capacities
// are not enforced, and `ApuFree` is not served (no call site seen).
extern "win64" fn alloc(
    out: *mut u64,
    apu_address: *mut u32,
    bytes: u32,
    alignment: u32,
    kind: u32,
) -> u32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let Some(block) = zeroed(bytes.max(1) as usize, alignment.max(16) as usize) else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: the title's out-pointers; the second is optional.
    unsafe {
        out.write_unaligned(block);
        // Identity mapping: the audio address is the low half of the host
        // one, a guess until a run shows the title reading it.
        if let Some(apu) = apu_address.as_mut() {
            *apu = block as u32;
        }
    }
    eprintln!(
        "[audio] served without audio: {bytes:#x} bytes of kind {kind} at {block:#x}, \
         alignment {alignment:#x}"
    );
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    S_OK
}

/// A zeroed block of `bytes` aligned to `alignment`, never freed.
// shortcut: nothing the title gets here is released yet (shape-context
// release and ApuFree unseen); free once a run shows a release call.
fn zeroed(bytes: usize, alignment: usize) -> Option<u64> {
    let layout = Layout::from_size_align(bytes, alignment).ok()?;
    // SAFETY: the layout has a non-zero size.
    let address = unsafe { alloc_zeroed(layout) } as u64;
    (address != 0).then_some(address)
}

/// The served set-up exports, by the names the console's audio hardware
/// DLL gives them.
fn served(name: &str) -> Option<*const ()> {
    match name.split_once('!')?.1 {
        "ApuCreateHeap" => Some(create_heap as *const ()),
        "ApuAlloc" => Some(alloc as *const ()),
        "AcpHalAllocateShapeContexts" => Some(allocate_shape_contexts as *const ()),
        _ => None,
    }
}

/// Serves the title's audio processor set-up imports.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if let Some(function) = served(&slot.name) {
            // SAFETY: each reads only its register arguments, and lives as
            // long as the program.
            unsafe { table.insert(&slot.name, function) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_up_exports_are_served_by_name() {
        assert!(served("acphal.dll!ApuCreateHeap").is_some());
        assert!(served("acphal.dll!AcpHalAllocateShapeContexts").is_some());
        assert!(served("acphal.dll!ApuAlloc").is_some());
        assert!(served("acphal.dll!ApuFree").is_none());
        assert_eq!(create_heap(4 << 20, 0x226e00), S_OK);
    }

    #[test]
    fn shape_contexts_get_a_zeroed_buffer_of_count_by_64_bytes() {
        let mut contexts = [0u64; 8];
        contexts[COUNT_AT / 8] = 350;
        let raw = contexts.as_mut_ptr().cast::<u8>();
        assert_eq!(allocate_shape_contexts(raw), S_OK);
        let buffer = contexts[BUFFER_AT / 8] as *const u8;
        assert!(!buffer.is_null());
        assert_eq!(buffer as usize % 64, 0);
        // SAFETY: the buffer just handed out, 350 x 64 bytes.
        let bytes = unsafe { std::slice::from_raw_parts(buffer, 350 * CONTEXT_BYTES) };
        assert!(bytes.iter().all(|&b| b == 0));
        assert_eq!(allocate_shape_contexts(std::ptr::null_mut()), E_INVALIDARG);
    }

    #[test]
    fn heap_alloc_writes_an_aligned_zeroed_block() {
        let mut out = 0u64;
        let mut apu = 0u32;
        assert_eq!(alloc(&mut out, &mut apu, 0x222e00, 0x800, 2), S_OK);
        assert_ne!(out, 0);
        assert_eq!(out % 0x800, 0);
        assert_eq!(apu, out as u32);
        // SAFETY: the block just handed out.
        let bytes = unsafe { std::slice::from_raw_parts(out as *const u8, 0x222e00) };
        assert!(bytes.iter().all(|&b| b == 0));
        let mut only = 0u64;
        assert_eq!(alloc(&mut only, std::ptr::null_mut(), 0x40, 0, 1), S_OK);
        assert_ne!(only, 0);
        assert_eq!(
            alloc(std::ptr::null_mut(), &mut apu, 0x40, 0x800, 1),
            E_INVALIDARG
        );
    }
}
