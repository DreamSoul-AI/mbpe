//! Execute the reference suffix recurrence with the caller's NumPy float64 loops.
use std::ffi::c_void;

type LoopFn = unsafe extern "C" fn(
    context: *mut c_void,
    operands: *const *mut c_void,
    shape: *const isize,
    strides: *const isize,
    auxiliary: *mut c_void,
) -> i32;

#[repr(C)]
pub struct NumpyLoop {
    function: LoopFn,
    context: *mut c_void,
    auxiliary: *mut c_void,
}

const SCALAR_LEFT: [isize; 3] = [0, 8, 8];
const CONTIGUOUS: [isize; 3] = [8, 8, 8];

/// The caller holds both loop capsules and owns disjoint buffers of the
/// declared shape. State is a C-order (positions + 1) by (target + 1)
/// float64 array initialized to -infinity, with the last row's zero entry 0.
#[no_mangle]
pub unsafe extern "C" fn suffix_dispatch(
    grouped: *const f64,
    widths: *const usize,
    positions: usize,
    groups: usize,
    target: usize,
    state: *mut f64,
    scratch: *mut f64,
    add: &NumpyLoop,
    logaddexp: &NumpyLoop,
) -> i32 {
    let columns = target + 1;
    for row in (0..positions).rev() {
        let current = state.add(row * columns);
        let next = current.add(columns);
        for group in 0..groups {
            let width = *widths.add(group);
            let mass = grouped.add(row * groups + group);
            if width > target || !(*mass).is_finite() {
                continue;
            }
            let len = (columns - width) as isize;
            let sum_operands = [mass.cast_mut().cast(), next.cast(), scratch.cast()];
            let status = (add.function)(
                add.context,
                sum_operands.as_ptr(),
                &len,
                SCALAR_LEFT.as_ptr(),
                add.auxiliary,
            );
            if status != 0 {
                return 1;
            }
            let output = current.add(width).cast();
            let reduce_operands = [output, scratch.cast(), output];
            let status = (logaddexp.function)(
                logaddexp.context,
                reduce_operands.as_ptr(),
                &len,
                CONTIGUOUS.as_ptr(),
                logaddexp.auxiliary,
            );
            if status != 0 {
                return 2;
            }
        }
    }
    0
}
