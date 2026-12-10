#![forbid(unsafe_code)]
//! Pure-safe (`#![forbid(unsafe_code)]`) lossless + MinLZ B -> A -> C study crate.

pub mod filters;
pub mod offsets;
pub mod phase_a;
pub mod phase_b;
pub mod phase_c;
pub mod phase_d;
pub mod phase_d_sci;
pub mod safe_minlz;
pub mod safe_pivco;
