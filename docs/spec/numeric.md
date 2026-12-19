# Numeric setup and adaptive models

[Format guide](../../SPEC.md)

### 2.1 Numeric and Quick setup

A standalone lossless/Quick setup contains, in order:

```
tile_cols, tile_rows, tile_order, object_integrity    uvarints
numeric_head                                       see shared DATA grammar
scoped_checks                                      optional suffix, section 6.2
```

The four spatial/integrity fields have the same meanings as below. Derive the
coding-group grid from the numeric head's stripe rows/column width and image
geometry. Its fixed root models, maps, sample arithmetic, Quick controls and
remaining numeric head records follow the [shared DATA rules](lossless.md#2-data-chunk). Standalone research bank
bit 2 is not allocated here. No record-63 model switching is introduced for
standalone numeric/Quick; its main records remain kind 59 with mandatory
`unit_id` followed directly by the existing stripe entropy.

Writer policy is independent of this grammar. Completed ordinary numeric/Quick
images use one coding-group column per spatial tile and a front directory.
A tile contains one native stripe, or enough shorter stripes for a nominal
height of at least 64 pixel rows, clipped at the image edge. This bounds fetch
granularity without a marker pair per tiny source stripe. Large-image crops
avoid the previous image-sized tile policy and directory EOF probe. Explicit spatial writers retain caller-selected multi-group tiles and
order; forward-only writers retain their publication and index strategy. Old
valid V4 tile layouts and tail directories remain readable. Re-upgrading an
already-V4 file retains its bytes rather than silently retuning its layout.

Legacy index/reservation/ordinal head records 10, 12 and 37 are invalid.
Directory placement is common to all payloads and is not a numeric model record. Numeric root models belong to
setup rather than separate directory entries. A numeric directory's main
entries use role 0 and follow each tile's complete group schedule. Ignorable
even objects may occur before/between tiles or between their children, without
advancing that schedule; their ordinal is global among ignorable objects.

The semantic setup is the four spatial/integrity values and complete immutable
numeric head above; its outer length and following placement are not part of
those bytes. Directory/padding bytes have separate index/input/work admission
rather than inflating the semantic header budget. Explicit numeric outer-file,
forward-directory, ordinary entry points and indexed-tile adapters are
implemented; their qualification is tracked in the implementation coverage.

#### 2.1.1 Unified Adaptive rANS Models (Feature 33: `adaptive_models`)

In V4 standalone numeric setup (header version 4), the numeric head's presence
bitfield selects the available coders and shared dictionary.

| Presence bit | Mask | Feature bit | Meaning |
|---|---|---|---|
| 5 (`H_ZSTD_GROUPS`) | `0x20` | 34 (`zstd_groups`) | Enables Zstd filter groups (compacted group tag `1`). |
| 6 (`H_ZSTD_DICT`) | `0x40` | 35 (`zstd_dict`) | Shared Zstd dictionary setup record. |
| 7 (`H_ADAPTIVE_MODELS`) | `0x80` | 33 (`adaptive_models`) | Replaces root slot models with the V4 `AdaptiveModelTable` below. |
| 8 (`H_FAST_LZ`) | `0x100` | 36 (`fast_lz`) | Enables Fast LZ groups (compacted group tag `2`). |

Presence bit 7 (`H_ADAPTIVE_MODELS`) is invalid in header versions 2 and 3 and
in nested numeric heads. Setting bit 7 requires declaring feature 33
(`adaptive_models`), clearing bits 2 (`H_LAB_BANK`), 3 (`H_QUICK`), and 4
(`H_QUICK_BITS`), and setting `lanes = 16` whenever any declared model uses
`ClusteredRes` or `NorthOnly`. Presence bit 9 (`0x200`) and higher, and
feature bit 37 and higher, are unallocated (`Unsupported`).

##### Compacted kind-59 group coder tags

Up to three coder families may be enabled in one V4 standalone numeric setup:
Adaptive/baseline rANS (`!H_QUICK`, tag `0`), Zstd filters (`H_ZSTD_GROUPS`,
tag `1`), and Fast LZ (`H_FAST_LZ`, tag `2`). When two or more families are
enabled, each kind-59 group begins with a 1-byte coder tag (`0`, `1`, or `2`);
tags `3..=255` or any tag whose family is disabled are `Corrupt`. When only one
family is enabled, the tag byte is omitted.

##### `AdaptiveModelTable` setup grammar

When bit 7 (`H_ADAPTIVE_MODELS`) is set, [channel maps](lossless.md#21-channel-maps), palette (bit 0), and
optional head records (bit 1) govern coded slot
count (`num_slots`), per-slot coded depth, 64-bit hi/lo word splitting, and
sample-domain inversion (including self-inverse `F16` ordering
`f16_order(v) = v ^ (((v as i16) >> 15) as u16 & 0x7FFF)`). The root slot
models are omitted (when bit 0 is set, the `models_len` blob carries only
the palette `Model`; when bit 0 is clear, `models_len` is omitted). Immediately
after the optional head records, read:

```
adaptive_table_len   uvarint          (1..=262144; 256 KiB cap)
table_flags          u8               bit 0: per_slot_select
                                      bit 1: allow_const_slot
                                      bits 2..=7: reserved (must be 0)
model_count          u8               (1..=16)
models[model_count]  AdaptiveModelDef (exact length == adaptive_table_len)
```

Each `AdaptiveModelDef` contains, in order:

1. `header_0: u8`:
   - bits `0..=2` `ctx_model`: `0` = `NeighbourSum`, `1` = `ClusteredRes`,
     `2` = `NorthOnly`, `3..=7` = reserved (`Corrupt`).
   - bits `3..=4` `scale_code`: `0` -> `log_m = 8` (`M = 256`), `1` -> `log_m = 9`
     (`M = 512`), `2` -> `log_m = 10` (`M = 1024`), `3` = reserved (`Corrupt`).
   - bits `5..=6` `pred_set`: `0` = `Base7`, `1` = `Mod10`, `2` = `Nctx5`,
     `3` = reserved (`Corrupt`).
   - bit `7` `table_scope`: `0` = `SetupImmutable`, `1` = `InlinePerGroup`.
2. `header_1: u8`:
   - bits `0..=1` `nctx_code`: `0` -> `nctx = 4`, `1` -> `nctx = 8`,
     `2` -> `nctx = 16`, `3` = reserved (`Corrupt`).
   - bit `2` `allow_runs`: zero-run token coding enabled.
   - bit `3` `cross_channel`: cross-channel context enabled.
   - bit `4` `direct_u8`: direct 8-bit residual symbols (requires `allow_runs == 0`
     and `max_depth <= 8`; `Corrupt` otherwise).
   - bit `5` `per_slot_predictors`: `0` = shared per-row predictors once per
     group; `1` = independent per-slot per-row predictors.
   - bits `6..=7`: reserved (nonzero = `Corrupt`).
   - Syntactic checks: `ClusteredRes` and `NorthOnly` require `lanes == 16`;
     `NorthOnly` requires `nctx == 4`.
3. `token_params` (omitted when `direct_u8 == 1`): `k: u8`, `m: u8`
   (`k <= 16`, `m <= 4`, `k <= max_depth`, and `k >= m` when `max_depth >= m`),
   followed by `rk: u8`, `rm: u8` (`rk <= 16`, `rm <= 4`, `rk >= rm`) when
   `allow_runs == 1`. Every coded slot's token alphabet must fit in `1..=256`.
4. `ctx_params`:
   - `NeighbourSum`: `ctx_shift: u8` (`<= 31`) when `max_depth > 16`; omitted otherwise.
   - `ClusteredRes`: `ctx_shift: u8` (`<= 24`) when `max_depth > 8`; omitted otherwise.
   - `NorthOnly`: `thresh_mode: u8` (`0` = default thresholds: `[0, 6, 24]` for
     U8 / `P_NCTX_U8`, `[16, 128, 1024]` for U16/F16 / `P_NCTX_U16`;
     `1` = three explicit `uvarint` thresholds `t0 < t1 < t2 <= 2^24`;
     `2..=255` = `Corrupt`).
5. `slot_tables` (present iff `table_scope == SetupImmutable`, repeated for each
   of the `num_slots` coded slots):
   - Context map: for `NeighbourSum` with `nctx == 4`, 4 bytes packing 16
     2-bit entries (low bits first); for `NeighbourSum` with `nctx > 4`, 8 bytes
     packing 16 4-bit entries; for `ClusteredRes`, 32 bytes packing 64 4-bit
     entries (every entry `< nctx`); for `NorthOnly`, omitted.
   - `nctx` exact frequency tables encoded with the unified `freq` codec below
     (`allow_unused = false`), summing to `M = 2^log_m`. When `allow_runs == 1`,
     any nonzero frequency on a run token past `RUN_CAP = 32768` is `Corrupt`.

Any reserved bit, out-of-range field, unnormalized table, run token past
`RUN_CAP`, or trailing byte inside `adaptive_table_len` is `Corrupt`. The sum
of expanded setup LUT bytes `sum(num_slots * nctx * 2^log_m * 4)` across all
`SetupImmutable` models must not exceed `2,097,152` bytes (2 MiB, an active
normative check enforced before allocation; `Corrupt` otherwise) and is charged
against the decoder's retained model budget before allocating any LUT. Setup
work admission charges `adaptive_table_len + 1 + expanded_lut_bytes / 1024`
work units.

##### Unified exact frequency-table codec (`freq`)

Shared by both `SetupImmutable` and `InlinePerGroup` models for alphabets
`1..=256` and scales `M ∈ {256, 512, 1024}`:

- `mode = 0` (unused): allowed only for `InlinePerGroup` contexts with
  `ctx > 0` (`Corrupt` for `SetupImmutable` and for `NorthOnly` context 0).
  Marks every entry as missing; referencing it while decoding a pixel is `Corrupt`.
- `mode = 1` (singleton): `sym: u8` (`< alphabet_size`), implicit frequency `M`.
- `mode = 2` (sparse exact): `nz: uvarint` (`2..=alphabet_size`), then `nz`
  strictly increasing `(sym: u8, freq: uvarint)` pairs (`1 <= freq <= M`)
  summing to `M`.
- `mode = 3` (zero-run exact): walks `sym = 0..alphabet_size`; byte `0` followed
  by `run: u8` (`1..=alphabet_size - sym`) skips `run` zeros; `1..=127` sets
  `freq = first`; `128..=255` followed by `hi: u8` (`1..=8`, and `<= 4` when
  `M = 512`) sets `freq = (first & 127) + (hi << 7)`. Must cover all
  `alphabet_size` symbols and sum to exactly `M`.
- `mode = 4..=255`: reserved (`Corrupt`).

##### Enumerated admitted profiles

Any syntactically valid `AdaptiveModelDef` whose parameter tuple is outside the
table below, or any table setting `table_flags.allow_const_slot == 1` when not
every declared model uses `NorthOnly`, is rejected with `Error::Unsupported` at
setup time before allocating LUTs. Adding a new profile or admitting a reserved
flag combination in a future revision requires a new feature bit.

| Profile | `ctx_model` | `log_m` | `nctx` | `pred_set` | `table_scope` | Flags & tokens | Admitted sample layouts & `inter` |
|---|---|---|---|---|---|---|---|
| `P_NSUM_STD` | `NeighbourSum (0)` | `10` | `4` | `Base7 (0)` | `SetupImmutable (0)` | `allow_runs=1`, `direct_u8=0`, `per_slot_predictors=0`, `TokenCfg::v1(k, m, max_depth)` | All coded depths `1..=32` (including 64-bit hi/lo split); `inter` **supported**. |
| `P_CRES_L8` | `ClusteredRes (1)` | `8` | `8` | `Mod10 (1)` | `SetupImmutable (0)` | `allow_runs=1`, `cross_channel=(color_slots>=3)`, `direct_u8=0`, `per_slot_predictors=1`, `k∈{3,4,5}, m=2, rk=k, rm=2`, `ctx_shift=0` | Exact identity U8 Gray/RGB/RGBA (including `MapMode::Const` alpha with 3 coded slots); `inter` **Unsupported**. |
| `P_CRES_L9` | `ClusteredRes (1)` | `9` | `8` or `16` | `Mod10 (1)` | `SetupImmutable (0)` | `allow_runs=1`, `cross_channel=(color_slots>=3)`, `direct_u8=0`, `per_slot_predictors=1`, `k∈{3,4,5}, m=2, rk=k, rm=2`; `ctx_shift=0` (U8) or `ctx_shift∈0..=15` (U16/F16; `16..=24` **Unsupported**) | Exact identity U8, U16, or F16 Gray/RGB/RGBA (including `MapMode::Const` alpha with 3 coded slots; `U32`/`F32`/wider **Unsupported**); `inter` **Unsupported**. |
| `P_NCTX_U8` | `NorthOnly (2)` | `9` | `4` | `Nctx5 (2)` | `InlinePerGroup (1)` | `allow_runs=0`, `cross_channel=0`, `direct_u8=1`, `per_slot_predictors=1`, `thresh_mode=0`; admits `allow_const_slot ∈ {0, 1}` | Exact identity U8 Gray/RGB/RGBA; `inter` **Unsupported**. |
| `P_NCTX_U16` | `NorthOnly (2)` | `9` | `4` | `Nctx5 (2)` | `InlinePerGroup (1)` | `allow_runs=0`, `cross_channel=0`, `direct_u8=0`, `per_slot_predictors=1`, `k=4, m=2` (64 tokens), `thresh_mode=0`; admits `allow_const_slot ∈ {0, 1}` | Exact identity U16/F16 Gray/RGB/RGBA (`U32`/`F32`/wider **Unsupported**); `inter` **Unsupported**. |

##### Unified canonical predictor numbering & `ClusteredRes` context derivation

All profiles share one canonical predictor ID table (`0..=9`), evaluated in
unsigned `D`-bit wrapping arithmetic (`D ∈ {8, 16}` for `Mod10`/`Nctx5`;
with lane-local borders `W = N, NW = N` at `lx = 0`, `NE = N` at `lx + 1 = w_l`,
and row 0 using `P_W` with `W = 0` at `lx = 0`):

- `0 = W`, `1 = N`, `2 = AvgWN = (W + N) >> 1`, `3 = MED`, `4 = Grad = W + N - NW`,
  `5 = Paeth`, `6 = AvgWNe = (W + NE) >> 1`,
- `7 = ClampedGradMod = W + clamp(dn - dnw, min(0, dn, dne), max(0, dn, dne))`
  where `dn, dnw, dne` are signed `D`-bit differences from `W` (`dn - dnw`
  saturating in `i8`/`i16`),
- `8 = AvgNNeMod = N + ((NE - N) as signed >> 1)`,
- `9 = Planar3Mod = W + (((3 * dn - 2 * dnw + 2) >> 2) truncated to D bits)`
  evaluated in `i32` with `dn = (N - W) as i8/i16`, `dnw = (NW - W) as i8/i16`.

`Base7` admits `0..=6` (and reuses `7 = Ref`, `8 = RefW`, `9 = RefN`
exclusively when `inter == true` on `P_NSUM_STD`); `Mod10` admits `0..=9`;
`Nctx5` admits `{0, 1, 2, 3, 7}` directly without remapping. Any predictor ID
outside the model's admitted set is `Corrupt`.

For `P_CRES_L8` and `P_CRES_L9`, each decoded zigzag residual `u` (`0..=255` on
U8, `0..=65535` on U16/F16) is stored in the per-lane 8-bit `Grid3Res` residual
history as `res_ctx8(u, ctx_shift) = min(u >> ctx_shift, 255)` (identity on U8
where `ctx_shift == 0`). Zero-run tokens emit `run_len` exact zeros (`u = 0`,
`res_ctx8 = 0`). At lane step `(lx, dy)` with neighbor history codes
`uw` (`0` if `lx == 0`), `un` (`0` if `dy == 0`), `unw` (`un` if `lx == 0`,
`0` if `dy == 0`), `une` (`un` if `lx + 1 == w_l`, `0` if `dy == 0`), and
slot-0 history `u_cr` (when `cross_channel` and slot `s ∈ {1, 2}`):

```text
base_sum = (uw + un) if (lx>0 && dy>0) else (2*uw) if lx>0 else (2*un) if dy>0 else 0
act      = (base_sum << 1) + unw + une
act8     = min(bitlen(act), 7)
cr_bit   = (u_cr > 2) if (cross_channel && s in {1, 2}) else (unw + une > uw + un + 2)
raw_ctx  = (act8 << 3) | (cr_bit << 2) | ((uw & 1) << 1) | (un & 1)   // 0..=63
ctx      = ctx_map[raw_ctx]                                           // 0..nctx
```

##### Kind-59 Adaptive rANS group payload

Each Adaptive rANS group (tag `0` body when `H_ADAPTIVE_MODELS == 1`) begins
with `model_select`:

- Omitted when `model_count == 1` (all slots use model `0`).
- One `uvarint` model ID (`< model_count`) when `per_slot_select == 0`.
- One byte packing 2 bits per slot (low bits first, unused high bits must be 0,
  each entry `< model_count`) when `per_slot_select == 1`, `model_count <= 4`,
  and `num_slots <= 4`.
- `num_slots` `u8` bytes (each `< model_count`) otherwise.

All slots selected in one group must belong to the same `ctx_model` family
(`Unsupported` if mixed within one group). When `H_PALETTE` or `H_RECORDS`
enables special stripes (`decor ∈ {0x80..=0x84}`: palette, bilevel, or
template stripes), special stripes must select canonical `model_id == 0` on all
slots (`Corrupt` otherwise) and follow their stripe grammar starting at
`decor`.

Otherwise, the group continues with `decor: u8` (`0` = None; `1..=3` on
`P_NSUM_STD`; `1` = SubGreen (`[G, R - G, B - G, (A)]`) on `P_CRES_*` and
`P_NCTX_*`; `4` = `DECOR_ADAPT_PIX`, strictly requiring feature 32
`adaptive_color`, **8-bit** 3+-channel color slots, and `!inter` — `Corrupt`
on U16/F16 — followed by `AdaptWeights` for `active` lanes) and the profile
payload:

- **`P_NSUM_STD`**: `ceil(rows / 2)` nibble-packed shared row predictors (low
  nibble first, unused high nibble 0; row 0 in `{P_W}` or `{P_W, P_REF}` when
  `inter`), then for each slot: `active` LE `u32` initial rANS states
  (`>= 65536`), `word_count: uvarint`, and `word_count` LE `u16` words.
- **`P_CRES_L8` / `P_CRES_L9`**: for each coded slot: `ceil((rows - 1) / 2)`
  nibble-packed `Mod10` predictors for rows `1..rows` (row 0 implicit `P_W`,
  unused high nibble 0), `active` LE `u32` initial states (`>= 65536`),
  `word_count: uvarint`, and `word_count` LE `u16` words.
- **`P_NCTX_U8` / `P_NCTX_U16`**: for each slot: when `allow_const_slot == 1`,
  `slot_mode: u8` (`0` = constant sample value `u8` for U8 or `u16 LE` for
  U16/F16, skipping predictors, tables, and rANS stream; `1` = coded;
  `2..=255` = `Corrupt`). For each coded slot: `ceil((rows - 1) / 2)`
  nibble-packed `Nctx5` predictors for rows `1..rows` (row 0 implicit `P_W`,
  unused high nibble 0), four inline `freq` tables (`M = 512`, context 0 must
  be populated, cumulative inline table wire bytes across all slots in the
  group `<= 16,384` bytes), **16** LE `u32` initial states (`>= 65536`,
  covering all 16 SIMD lanes), `word_count: uvarint`
  (`<= rows * steps * 16 * (2 if wide else 1)`), and `word_count` LE `u16` words.

All 16-lane rANS profiles use lower bound `B = 2^16 = 65536` and scale
`M = 2^log_m`. Upon completing the final row of every coded slot, the word
cursor must equal `word_count`, every run counter must be zero, every lane
state (`active` lanes for `P_NSUM_STD`/`P_CRES_*`, all 16 lanes for
`P_NCTX_*`, and inactive lanes initialized to `65536`) must equal `65536`, no
decoded symbol may reference an unused (`mode = 0`) inline context, and zero
trailing bytes may remain in the group payload; any violation is `Corrupt`.

Coding profiles (`narrow-still`, `exact-numeric`, `complete-v4`) admit
`H_ADAPTIVE_MODELS` wherever their sample-layout and depth rules already permit
lossless coding (`narrow-still`: exact U8/U16/F16 Gray/GrayAlpha/RGB/RGBA with
`max_slot_bits <= 16`; `exact-numeric` and `complete-v4`: all exact sample
types and layouts).
