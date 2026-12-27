// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! SIMD-block encoder parser and stream coder.

mod encode;
mod parse_best;
mod parse_block;
mod parse_fast;
mod parse_ultra;

pub(crate) use encode::{
    Knobs, LEVEL_FASTEST, LEVEL_SMALLEST, LEVEL_SUPER_FAST, LEVEL_ULTRA, Scratch,
    encode_block_simd_knobs,
};
