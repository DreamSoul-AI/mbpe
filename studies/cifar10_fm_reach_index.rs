use std::slice;

/// Buffers are contiguous, non-overlapping, and sized by the Python wrapper.
#[no_mangle]
pub unsafe extern "C" fn build_reach_index(
    widths: *const u8,
    classes: usize,
    deltas: *const u8,
    groups: usize,
    rows: usize,
    columns: usize,
    masks: *mut u8,
    offsets: *mut usize,
    ids: *mut isize,
) {
    let widths = slice::from_raw_parts(widths, classes);
    let deltas = slice::from_raw_parts(deltas, groups);
    let masks = slice::from_raw_parts_mut(masks, rows * columns);
    let set_count = 1 << groups;
    let offsets = slice::from_raw_parts_mut(offsets, set_count + 1);
    let ids = slice::from_raw_parts_mut(ids, classes * (set_count / 2));

    let (first, rest) = masks.split_at_mut(columns);
    first.fill(0);
    for (group, &delta) in deltas.iter().enumerate() {
        if let Some(mask) = first.get_mut(usize::from(delta)) {
            *mask |= 1 << group;
        }
    }
    let mut reachable = first;
    for row in rest.chunks_exact_mut(columns) {
        row.fill(0);
        for (group, &delta) in deltas.iter().enumerate() {
            if let Some(tail) = row.get_mut(usize::from(delta)..) {
                for (mask, &suffix) in tail.iter_mut().zip(reachable.iter()) {
                    *mask |= u8::from(suffix != 0) << group;
                }
            }
        }
        reachable = row;
    }

    let token_bits: Vec<_> = widths
        .iter()
        .map(|width| 1 << deltas.iter().position(|delta| delta == width).unwrap())
        .collect();
    let mut cursor = 0;
    for (mask, offset) in offsets[..set_count].iter_mut().enumerate() {
        *offset = cursor;
        for (token, &bit) in token_bits.iter().enumerate() {
            if mask & bit != 0 {
                ids[cursor] = token as isize;
                cursor += 1;
            }
        }
    }
    offsets[set_count] = cursor;
}
