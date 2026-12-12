#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;

mod pivco {
    include!("pivco_core.rs");
}

fuzz_target!(|data: &[u8]| {
    pivco::run(data);
});
