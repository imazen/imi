#![no_main]

libfuzzer_sys::fuzz_target!(|input: &[u8]| imij_fuzz::archive_table_structured::check(input));
