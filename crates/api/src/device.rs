//! The title's graphics device (§5 step 3): `D3D12XboxCreateDevice` gives a
//! device object so the title's start-up gets past device creation and a
//! run shows, method by method, what the translator must serve first. No
//! method is served yet: each is counted, and named once on stderr with its
//! first call's arguments.
//!
//! The console's graphics objects keep their reference count in the object
//! itself, which the title's inline `AddRef` and `Release` change directly,
//! so the object holds zeroed room for such fields after its vtable.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

const S_OK: u32 = 0;
const E_NOTIMPL: u32 = 0x8000_4001;
const E_POINTER: u32 = 0x8000_4003;

/// Vtable slots, `IUnknown`'s three included: more than the console's
/// device interfaces have, so a call past their end still lands here.
const SLOTS: usize = 256;

/// Bytes of the title's creation parameters named on stderr.
const PARAMETER_BYTES: usize = 64;

#[repr(transparent)]
struct Vtable([*const (); SLOTS]);
// SAFETY: immutable, and it names only functions.
unsafe impl Sync for Vtable {}

/// The device: its vtable, then room for the fields the title's inline
/// methods touch.
// shortcut: one device for the process, its fields never read by the
// host; give each device its own state when the translator serves one.
#[repr(C)]
struct Device {
    vtable: &'static Vtable,
    _fields: [AtomicU64; 31],
}

static DEVICE: Device = Device {
    vtable: &VTABLE,
    _fields: [const { AtomicU64::new(0) }; 31],
};

/// Which methods have been named on stderr, one bit each.
static NAMED: [AtomicU64; SLOTS / 64] = [const { AtomicU64::new(0) }; SLOTS / 64];

/// A call on method `n` with its first three argument registers, printed
/// and never read through: counted, named once, answered `E_NOTIMPL`.
fn unserved(n: usize, args: [usize; 3]) -> u32 {
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    let bit = 1 << (n % 64);
    if NAMED[n / 64].fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        let [a, b, c] = args;
        eprintln!(
            "[graphics] device method {n} (vtable +{:#x}) not served; first call's \
             arguments {a:#x} {b:#x} {c:#x}",
            n * 8
        );
    }
    E_NOTIMPL
}

extern "win64" fn method<const N: usize>(
    _this: *const Device,
    a: usize,
    b: usize,
    c: usize,
) -> u32 {
    unserved(N, [a, b, c])
}

macro_rules! vtable {
    ($($n:literal)*) => {
        Vtable([$(method::<$n> as *const (),)*])
    };
}

/// Every slot is unserved, `IUnknown`'s too: the console's device answers
/// them inline or through its own, and run 21 shows which the title calls.
static VTABLE: Vtable = vtable!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 164 165 166 167 168 169 170 171 172 173 174 175 176 177 178 179 180 181 182 183 184 185 186 187 188 189 190 191 192 193 194 195 196 197 198 199 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 220 221 222 223 224 225 226 227 228 229 230 231 232 233 234 235 236 237 238 239 240 241 242 243 244 245 246 247 248 249 250 251 252 253 254 255);

/// `D3D12XboxCreateDevice(adapter, parameters, riid, out)`: the one device,
/// for any interface, its parameters named on stderr.
// shortcut: any interface id is taken as the device interface and the
// parameters are only logged; check both when the translator serves the
// device (step 3).
extern "win64" fn create_device(
    _adapter: *const c_void,
    parameters: *const [u8; PARAMETER_BYTES],
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    with_run(|r| r.hatches.add(Hatch::GraphicsNotServed));
    // SAFETY: the title's IID and parameters, when not null.
    let (iid, parameters) = unsafe { (iid.as_ref(), parameters.as_ref()) };
    eprintln!("[graphics] device made for interface {iid:02x?}, parameters {parameters:02x?}");
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = (&DEVICE as *const Device).cast() };
    S_OK
}

/// Serves `D3D12XboxCreateDevice`.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        let name = slot.name.to_ascii_lowercase();
        if name == "d3d12_xs.dll!d3d12xboxcreatedevice"
            || name == "d3d12_x.dll!d3d12xboxcreatedevice"
        {
            // SAFETY: the console function's signature, no stack arguments,
            // and it lives as long as the program.
            unsafe { table.insert(&slot.name, create_device as *const ()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_device_is_given_and_its_methods_are_unserved() {
        let mut out = std::ptr::null();
        let parameters = [7u8; PARAMETER_BYTES];
        assert_eq!(
            create_device(std::ptr::null(), &parameters, &[1; 16], &mut out),
            S_OK
        );
        assert_eq!(out, (&DEVICE as *const Device).cast());
        assert_eq!(
            create_device(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &mut out
            ),
            S_OK
        );
        assert_eq!(
            create_device(
                std::ptr::null(),
                &parameters,
                &[1; 16],
                std::ptr::null_mut()
            ),
            E_POINTER
        );
        for n in [0, 3, 200, SLOTS - 1] {
            // SAFETY: every slot takes `this` and three values.
            let f: extern "win64" fn(*const Device, usize, usize, usize) -> u32 =
                unsafe { std::mem::transmute(DEVICE.vtable.0[n]) };
            assert_eq!(f(&DEVICE, 1, 2, 3), E_NOTIMPL, "{n}");
        }
    }
}
