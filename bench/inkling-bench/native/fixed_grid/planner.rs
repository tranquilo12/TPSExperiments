//! ABI 1.0 uses only caller-owned, fixed-width records.
use std::{mem::size_of, panic::catch_unwind, ptr};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Caps {
    size: u32,
    family9: u32,
    simd: u32,
    thread_limit: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Layer {
    size: u32,
    experts: u32,
    top_k: u32,
    k: u32,
    n: u32,
    bits: u32,
    group: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Request {
    size: u32,
    schedule: u32,
    rows: u32,
    slots: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dispatch {
    size: u32,
    schedule: u32,
    groups: [u32; 3],
    local: [u32; 3],
}
#[repr(C)]
pub struct Error {
    size: u32,
    field: u32,
}

fn plan(c: Caps, l: Layer, r: Request) -> Result<Dispatch, (u32, u32)> {
    if c.family9 == 0 || c.simd != 32 || c.thread_limit < 64 {
        return Err((1, 1));
    }
    if !(1..=8).contains(&r.rows) || (l.experts, l.top_k) != (128, 8) {
        return Err((1, 2));
    }
    if !matches!((l.bits, l.group), (4, 16) | (8, 32))
        || !matches!((l.k, l.n), (2304, 1152) | (1152, 2304))
    {
        return Err((1, 3));
    }
    let routes = r.rows.checked_mul(l.top_k).ok_or((2, 2))?;
    let slots = match r.schedule {
        1 if r.slots == 0 => routes,
        2 if (1..=routes).contains(&r.slots) => r.slots,
        1 | 2 => return Err((2, 4)),
        _ => return Err((1, 5)),
    };
    Ok(Dispatch {
        size: size_of::<Dispatch>() as u32,
        schedule: r.schedule,
        groups: [1, l.n / 8, slots],
        local: [32, 2, 1],
    })
}
#[no_mangle]
pub extern "C" fn imc_abi_version() -> u32 {
    1 << 16
}

/// The C caller supplies aligned live records with at least a size prefix.
/// The size of every record is checked before any other field is accessed.
#[no_mangle]
pub unsafe extern "C" fn imc_make_plan_v1(
    c: *const Caps,
    l: *const Layer,
    r: *const Request,
    out: *mut Dispatch,
    err: *mut Error,
) -> u32 {
    catch_unwind(|| {
        for (p, n) in [
            (c.cast::<u32>(), size_of::<Caps>()),
            (l.cast(), size_of::<Layer>()),
            (r.cast(), size_of::<Request>()),
            (out.cast_const().cast(), size_of::<Dispatch>()),
            (err.cast_const().cast(), size_of::<Error>()),
        ] {
            if p.is_null() || (ptr::read(p) as usize) < n {
                return 2;
            }
        }
        match plan(*c, *l, *r) {
            Ok(v) => {
                out.write(v);
                (*err).field = 0;
                0
            }
            Err((code, field)) => {
                (*err).field = field;
                code
            }
        }
    })
    .unwrap_or(7)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dimensions_and_admission() {
        let c = Caps {
            size: 16,
            family9: 1,
            simd: 32,
            thread_limit: 1024,
        };
        let l = Layer {
            size: 28,
            experts: 128,
            top_k: 8,
            k: 2304,
            n: 1152,
            bits: 4,
            group: 16,
        };
        let mut r = Request {
            size: 16,
            schedule: 2,
            rows: 8,
            slots: 32,
        };
        assert_eq!(size_of::<Dispatch>(), 32);
        assert_eq!(std::mem::offset_of!(Dispatch, local), 20);
        assert_eq!(plan(c, l, r).unwrap().groups, [1, 144, 32]);
        r.slots = 65;
        assert_eq!(plan(c, l, r).unwrap_err().0, 2);
        r.schedule = 1;
        r.slots = 0;
        assert_eq!(plan(c, l, r).unwrap().groups, [1, 144, 64]);
        r.rows = u32::MAX;
        assert!(plan(c, l, r).is_err());
    }

    #[test]
    fn ffi_prefix_and_field_errors() {
        let c = Caps {
            size: 16,
            family9: 1,
            simd: 32,
            thread_limit: 1024,
        };
        let mut l = Layer {
            size: 28,
            experts: 128,
            top_k: 8,
            k: 2304,
            n: 1152,
            bits: 4,
            group: 16,
        };
        let mut r = Request {
            size: 16,
            schedule: 2,
            rows: 8,
            slots: 32,
        };
        let mut out = Dispatch {
            size: 32,
            schedule: 0,
            groups: [0; 3],
            local: [0; 3],
        };
        let mut err = Error { size: 8, field: 0 };
        assert_eq!(imc_abi_version(), 1 << 16);
        assert_eq!(std::mem::align_of::<Dispatch>(), 4);
        assert_eq!(
            (
                size_of::<Caps>(),
                size_of::<Layer>(),
                size_of::<Request>(),
                size_of::<Error>()
            ),
            (16, 28, 16, 8)
        );
        unsafe {
            assert_eq!(imc_make_plan_v1(&c, &l, &r, &mut out, &mut err), 0);
            assert_eq!(out.local, [32, 2, 1]);
            r.size = 4;
            assert_eq!(imc_make_plan_v1(&c, &l, &r, &mut out, &mut err), 2);
            assert_eq!(imc_make_plan_v1(ptr::null(), &l, &r, &mut out, &mut err), 2);
            r.size = 16;
            r.schedule = 3;
            assert_eq!(imc_make_plan_v1(&c, &l, &r, &mut out, &mut err), 1);
            assert_eq!(err.field, 5);
            r.schedule = 2;
            l.k = u32::MAX;
            assert_eq!(imc_make_plan_v1(&c, &l, &r, &mut out, &mut err), 1);
        }
    }
}
