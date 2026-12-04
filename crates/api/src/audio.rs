//! The title's audio hardware set-up (§5 step 11, "the rest, by
//! frequency"). The host has no console audio processor, but the title
//! treats a failed set-up as fatal to engine init (run 47: about 25 init
//! steps skipped, then null writes), so the set-up is served with host
//! memory: heap creation succeeds, shape-context and heap allocation hand
//! out zeroed blocks, the processor is an object whose methods all succeed,
//! and the connection hands back zeroed records and a handle. The DSP
//! streams (static 99) get a status block each, and every command is done
//! at once with silence as its output. All are counted, since no audio is
//! processed.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::alloc::{alloc_zeroed, Layout};
use std::sync::OnceLock;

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

/// Methods on the audio processor object: the title checks slot 0 `(this,
/// 0x1000, 0x1000)` and slot 2 `(this, command, a, b, &dword, flag)`, and
/// calls slots 1 and 5 at shutdown (run 49). Room for more, all succeeding.
const PROCESSOR_SLOTS: usize = 16;

/// Any processor method but slot 2: success, nothing written.
extern "win64" fn processor_ok() -> u32 {
    S_OK
}

/// Slot 2, a command: logged, so runs show what the title sends.
extern "win64" fn processor_command(_this: *const u8, command: u32, a: u32, b: u32) -> u32 {
    eprintln!("[audio] served without audio: processor command {command:#x} ({a:#x}, {b:#x})");
    S_OK
}

/// The one processor object: just its method table pointer.
#[repr(C)]
struct Processor(*const usize);

/// The processor's method table, built once.
// shortcut: one process-wide table, fine while every processor behaves the
// same; give each object its own once a run needs per-object state.
static METHODS: OnceLock<[usize; PROCESSOR_SLOTS]> = OnceLock::new();

/// `AcpHalCreate(out)`: a processor object whose methods all succeed.
extern "win64" fn create(out: *mut *const Processor) -> u32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let methods = METHODS.get_or_init(|| {
        let mut methods = [processor_ok as *const () as usize; PROCESSOR_SLOTS];
        methods[2] = processor_command as *const () as usize;
        methods
    });
    // shortcut: one leaked object per call; the title creates it once (run 49).
    let object: &'static Processor = Box::leak(Box::new(Processor(methods.as_ptr())));
    // SAFETY: the title's out-pointer, checked above.
    unsafe { out.write_unaligned(object) };
    eprintln!("[audio] served without audio: processor object");
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    S_OK
}

/// Bytes per record the connect export hands back; the title indexes them
/// as `base + index * 0x280` (run 49).
const RECORD_BYTES: usize = 0x280;
/// Records handed back.
// shortcut: the title's record count is unknown; 256 is a generous guess,
// size it from a run once the title's highest index is seen.
const RECORDS: usize = 256;
/// The handle the connect export hands back; the second audio DLL's other
/// imports take it and are not served.
const CONNECTION: u64 = 0xa0d1_0001;

/// Where the connect info keeps the bytes it wants for its records (static
/// 99: 0x104000, 128 buffers of 0x280 input then 128 of 0x1e00 output).
const INFO_BYTES_AT: usize = 0xc;

/// `XApuConnect(info, records, handle)`: zeroed records, as many bytes as
/// the info asks for and at least [`RECORDS`] of them, and a non-zero
/// handle.
extern "win64" fn connect(info: *const u8, records: *mut u64, handle: *mut u64) -> u32 {
    if records.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    let asked = match info.is_null() {
        // SAFETY: the title's info, six dwords (static 99).
        false => unsafe { info.add(INFO_BYTES_AT).cast::<u32>().read_unaligned() as usize },
        true => 0,
    };
    let Some(block) = zeroed(asked.max(RECORDS * RECORD_BYTES), 64) else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: the title's out-pointers, checked above.
    unsafe {
        records.write_unaligned(block);
        handle.write_unaligned(CONNECTION);
    }
    eprintln!("[audio] served without audio: connection, {RECORDS} records at {block:#x}");
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    S_OK
}

/// The connection handle the DSP connect export hands back; activation
/// takes it and does not look at it.
const DSP_CONNECTION: u64 = 0xd5d0_0001;
/// Bytes of a stream's status block. The title reads dword +4 (the last
/// completed command) and dword +0xc (0 when fine), static 99.
const STATUS_BYTES: usize = 0x40;
const STATUS_DONE_AT: usize = 4;
const STATUS_ERROR_AT: usize = 0xc;
/// Where a command keeps its output page, and the page's bytes (static 99:
/// the title copies 0x1000 bytes out of it once the command is done).
const COMMAND_OUTPUT_AT: usize = 0x10;
const OUTPUT_BYTES: usize = 0x1000;

/// `XDspConnectWithMaximumStreamLimit(buffer, bytes, streams, a, b,
/// connection)`: a non-zero connection handle (static 99: the title keeps
/// it and passes it to every activation).
extern "win64" fn dsp_connect(
    _buffer: *mut u8,
    bytes: u32,
    streams: u32,
    _a: u32,
    _b: u32,
    connection: *mut u64,
) -> u32 {
    if connection.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's out-pointer, checked above.
    unsafe { connection.write_unaligned(DSP_CONNECTION) };
    eprintln!("[audio] served without audio: DSP connection, {bytes:#x} bytes, {streams} streams");
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    S_OK
}

/// `XDspActivate(connection, descriptor, status, stream)`: a zeroed status
/// block at `*status` and a stream handle at `*stream`. The handle is the
/// block's address, so a submit finds the block it completes. Without
/// these the title read a null status block on its first completed submit
/// (runs 96 to 99, title+0x4e5ad4d).
extern "win64" fn dsp_activate(
    _connection: u64,
    _descriptor: *const u8,
    status: *mut u64,
    stream: *mut u64,
) -> u32 {
    if status.is_null() || stream.is_null() {
        return E_INVALIDARG;
    }
    // shortcut: one leaked block per activation; free on XDspDeactivate once
    // a run shows streams churning (run 98: 18 activations).
    let Some(block) = zeroed(STATUS_BYTES, 64) else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: the title's out-pointers, checked above.
    unsafe {
        status.write_unaligned(block);
        stream.write_unaligned(block);
    }
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    S_OK
}

/// `XDspSubmitCommand(stream, command, id)`: the command is done at once.
/// Its id (one past the stream's last) goes to `*id` and to the status
/// block, the error word stays 0, and its output page is silence.
extern "win64" fn dsp_submit(stream: u64, command: *const u8, id: *mut u32) -> u32 {
    if stream == 0 || command.is_null() || id.is_null() {
        return E_INVALIDARG;
    }
    let status = stream as *mut u8;
    // SAFETY: `stream` is a status block `dsp_activate` handed out; the
    // command holds its output page pointer, a page of the title's DSP
    // buffer, at +0x10 (static 99).
    unsafe {
        let done = status.add(STATUS_DONE_AT).cast::<u32>();
        let next = done.read_unaligned().wrapping_add(1);
        let output = command
            .add(COMMAND_OUTPUT_AT)
            .cast::<*mut u8>()
            .read_unaligned();
        if !output.is_null() {
            output.write_bytes(0, OUTPUT_BYTES);
        }
        status.add(STATUS_ERROR_AT).cast::<u32>().write_unaligned(0);
        done.write_unaligned(next);
        id.write_unaligned(next);
    }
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
/// DLLs give them. The connection's other calls stay generic stubs: the
/// result count's 0 means nothing to dequeue (run 49).
fn served(name: &str) -> Option<*const ()> {
    match name.split_once('!')?.1 {
        "ApuCreateHeap" => Some(create_heap as *const ()),
        "ApuAlloc" => Some(alloc as *const ()),
        "AcpHalAllocateShapeContexts" => Some(allocate_shape_contexts as *const ()),
        "AcpHalCreate" => Some(create as *const ()),
        "XApuConnect" => Some(connect as *const ()),
        "XDspConnectWithMaximumStreamLimit" => Some(dsp_connect as *const ()),
        "XDspActivate" => Some(dsp_activate as *const ()),
        "XDspSubmitCommand" => Some(dsp_submit as *const ()),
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
        assert!(served("AcpHal.dll!AcpHalCreate").is_some());
        assert!(served("xapu.dll!XApuConnect").is_some());
        assert!(served("chad.dll!XDspActivate").is_some());
        assert!(served("chad.dll!XDspSubmitCommand").is_some());
        assert!(served("chad.dll!XDspConnectWithMaximumStreamLimit").is_some());
        assert!(served("xapu.dll!XApuGetResultCount").is_none());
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

    #[test]
    fn processor_object_methods_succeed() {
        type Method = extern "win64" fn(*const Processor, u32, u32, u32) -> u32;
        let mut object: *const Processor = std::ptr::null();
        assert_eq!(create(&mut object), S_OK);
        // SAFETY: the object just handed out, and its table of 16 methods.
        let methods = unsafe { std::slice::from_raw_parts((*object).0, PROCESSOR_SLOTS) };
        for (slot, &method) in methods.iter().enumerate() {
            // SAFETY: every slot takes at most these four register arguments.
            let method: Method = unsafe { std::mem::transmute::<usize, Method>(method) };
            assert_eq!(
                method(object, 2, 0xf0f0_f0f0, u32::MAX),
                S_OK,
                "slot {slot}"
            );
        }
        assert_eq!(create(std::ptr::null_mut()), E_INVALIDARG);
    }

    #[test]
    fn a_dsp_stream_completes_each_command_at_once_with_silence() {
        let mut connection = 0u64;
        let mut buffer = vec![0u8; 0x1000];
        assert_eq!(
            dsp_connect(buffer.as_mut_ptr(), 0x60000, 0x18, 0x80, 1, &mut connection),
            S_OK
        );
        assert_ne!(connection, 0);
        let (mut status, mut stream) = (0u64, 0u64);
        assert_eq!(
            dsp_activate(connection, std::ptr::null(), &mut status, &mut stream),
            S_OK
        );
        assert!(status != 0 && stream != 0);
        let mut output = vec![0x5au8; OUTPUT_BYTES + 1];
        let mut command = [0u64; 4];
        command[COMMAND_OUTPUT_AT / 8] = output.as_mut_ptr() as u64;
        // SAFETY: the status block just handed out, STATUS_BYTES long.
        let word = |at: usize| unsafe { ((status as usize + at) as *const u32).read() };
        for want in 1..=3 {
            let mut id = 0u32;
            assert_eq!(dsp_submit(stream, command.as_ptr().cast(), &mut id), S_OK);
            // The title waits for status +4 to equal the id, with +0xc 0.
            assert_eq!(
                (id, word(STATUS_DONE_AT), word(STATUS_ERROR_AT)),
                (want, want, 0)
            );
        }
        assert!(output[..OUTPUT_BYTES].iter().all(|&b| b == 0));
        assert_eq!(output[OUTPUT_BYTES], 0x5a, "only the page is written");
        let mut id = 0u32;
        assert_eq!(
            dsp_submit(0, command.as_ptr().cast(), &mut id),
            E_INVALIDARG
        );
        let null = std::ptr::null_mut();
        assert_eq!(
            dsp_activate(connection, std::ptr::null(), null, &mut stream),
            E_INVALIDARG
        );
        assert_eq!(
            dsp_connect(buffer.as_mut_ptr(), 0, 0, 0, 0, null),
            E_INVALIDARG
        );
    }

    #[test]
    fn connection_gives_zeroed_records_and_a_handle() {
        let (mut records, mut handle) = (0u64, 0u64);
        assert_eq!(connect(std::ptr::null(), &mut records, &mut handle), S_OK);
        assert_ne!(handle, 0);
        // SAFETY: the records just handed out.
        let bytes =
            unsafe { std::slice::from_raw_parts(records as *const u8, RECORDS * RECORD_BYTES) };
        assert!(bytes.iter().all(|&b| b == 0));
        // The info's fourth dword asks for more (static 99: 0x104000).
        let info = [1u32, 0x100, 2, 0x104000, 0, 1];
        assert_eq!(
            connect(info.as_ptr().cast(), &mut records, &mut handle),
            S_OK
        );
        // SAFETY: the records just handed out, as many bytes as asked.
        let bytes = unsafe { std::slice::from_raw_parts(records as *const u8, 0x104000) };
        assert!(bytes.iter().all(|&b| b == 0));
        assert_eq!(
            connect(std::ptr::null(), std::ptr::null_mut(), &mut handle),
            E_INVALIDARG
        );
    }
}
