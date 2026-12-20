//! Compact non-generic sort helpers to avoid per-closure monomorphization bloat.
//!
//! `core::slice::sort` monomorphizes quicksort, driftsort, smallsort, and pivot
//! selection per comparator closure; across `imij` those copies reach >175 KiB
//! of code on small tables (`<= 256` entries) and rare setup paths. These
//! `#[inline(never)]` heapsort wrappers keep worst-case `O(n log n)` time,
//! zero heap allocation, and a single compact machine-code copy per key type.

use core::cmp::Ordering;

#[inline]
fn heapsort_by<T: Copy>(s: &mut [T], cmp: &mut dyn FnMut(T, T) -> Ordering) {
    let n = s.len();
    if n <= 1 {
        return;
    }
    let mut sift_down = |s: &mut [T], mut root: usize, end: usize| loop {
        let mut child = root * 2 + 1;
        if child >= end {
            break;
        }
        if child + 1 < end && cmp(s[child], s[child + 1]) == Ordering::Less {
            child += 1;
        }
        if cmp(s[root], s[child]) == Ordering::Less {
            s.swap(root, child);
            root = child;
        } else {
            break;
        }
    };
    for start in (0..n / 2).rev() {
        sift_down(s, start, n);
    }
    for end in (1..n).rev() {
        s.swap(0, end);
        sift_down(s, 0, end);
    }
}

/// In-place `O(n log n)` unstable heapsort over an arbitrary slice using a
/// plain comparator function pointer (one compact instantiation per `T`, never
/// multiplied across enclosing generic `ReadAt` or closure types).
#[inline(never)]
pub(crate) fn sort_slice_by<T>(s: &mut [T], less: fn(&T, &T) -> bool) {
    let n = s.len();
    if n <= 1 {
        return;
    }
    let sift_down = |s: &mut [T], mut root: usize, end: usize| loop {
        let mut child = root * 2 + 1;
        if child >= end {
            break;
        }
        if child + 1 < end && less(&s[child], &s[child + 1]) {
            child += 1;
        }
        if less(&s[root], &s[child]) {
            s.swap(root, child);
            root = child;
        } else {
            break;
        }
    };
    for start in (0..n / 2).rev() {
        sift_down(s, start, n);
    }
    for end in (1..n).rev() {
        s.swap(0, end);
        sift_down(s, 0, end);
    }
}

/// In-place `O(n log n)` sort over `usize` indices using a dynamic comparator.
#[inline(never)]
pub(crate) fn sort_usize_by(s: &mut [usize], cmp: &mut dyn FnMut(usize, usize) -> Ordering) {
    heapsort_by(s, cmp);
}

/// In-place `O(n log n)` sort over `u64` keys using a dynamic comparator.
#[cfg(feature = "encode")]
#[inline(never)]
pub(crate) fn sort_u64_by(s: &mut [u64], cmp: &mut dyn FnMut(u64, u64) -> Ordering) {
    heapsort_by(s, cmp);
}

/// Reorders `items` in place so that the new `items[i]` is the old
/// `items[perm[i]]`, consuming `perm` as visited-cycle scratch.
pub(crate) fn apply_permutation<T>(items: &mut [T], perm: &mut [usize]) {
    debug_assert_eq!(items.len(), perm.len());
    for i in 0..perm.len() {
        if perm[i] == i || perm[i] == usize::MAX {
            continue;
        }
        let mut cur = i;
        loop {
            let next = perm[cur];
            perm[cur] = usize::MAX;
            if next == i || perm[next] == usize::MAX {
                break;
            }
            items.swap(cur, next);
            cur = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn sort_usize_and_u64_match_std_sort() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for n in [0usize, 1, 2, 3, 4, 5, 7, 16, 63, 256, 513] {
            let keys: Vec<u64> = (0..n).map(|_| next() % 19).collect();
            let mut got: Vec<usize> = (0..n).collect();
            let mut want = got.clone();
            sort_usize_by(&mut got, &mut |a, b| keys[b].cmp(&keys[a]).then(a.cmp(&b)));
            want.sort_by(|&a, &b| keys[b].cmp(&keys[a]).then(a.cmp(&b)));
            assert_eq!(got, want, "usize n={n}");

            #[cfg(feature = "encode")]
            {
                let mut got64 = keys.clone();
                let mut want64 = keys.clone();
                sort_u64_by(&mut got64, &mut |a, b| (a % 7, a).cmp(&(b % 7, b)));
                want64.sort_unstable_by_key(|&k| (k % 7, k));
                assert_eq!(got64, want64, "u64 n={n}");
            }
        }
    }

    #[test]
    fn apply_permutation_reorders_arbitrarily() {
        let mut seed = 0xdead_beef_cafe_babeu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for n in [0usize, 1, 2, 3, 4, 5, 17, 128] {
            let keys: Vec<u64> = (0..n).map(|_| next()).collect();
            let mut items: Vec<(u64, usize)> = keys
                .iter()
                .copied()
                .enumerate()
                .map(|(i, k)| (k, i))
                .collect();
            let mut want = items.clone();
            want.sort_unstable_by_key(|x| x.0);

            let mut perm: Vec<usize> = (0..n).collect();
            sort_usize_by(&mut perm, &mut |a, b| items[a].0.cmp(&items[b].0));
            apply_permutation(&mut items, &mut perm);
            assert_eq!(items, want, "perm n={n}");

            let mut slice_got: Vec<(u64, usize)> = keys
                .iter()
                .copied()
                .enumerate()
                .map(|(i, k)| (k, i))
                .collect();
            let mut slice_want = slice_got.clone();
            sort_slice_by(&mut slice_got, |a, b| a < b);
            slice_want.sort_unstable();
            assert_eq!(slice_got, slice_want, "sort_slice_by n={n}");
        }
    }
}
