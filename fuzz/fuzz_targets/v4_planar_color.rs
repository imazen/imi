#![no_main]

libfuzzer_sys::fuzz_target!(|input: &[u8]| imij_fuzz::v4_planar_color::check(input));
