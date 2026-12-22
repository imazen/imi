# Numeric setup and adaptive models

[Format guide](../../SPEC.md)

### 2.1 Numeric setup

A standalone lossless setup contains, in order:

```
tile_cols, tile_rows, tile_order                   uvarints
numeric_head                                       see shared DATA grammar
scoped_checks                                      optional suffix, section 6.1
```

The three spatial fields have the same meanings as below; per-object and
per-tile integrity use the unified `scoped_checks` suffix (section 6.1). Derive
the coding-group grid from the numeric head's stripe rows/column width and image
geometry. Its fixed root models, maps, sample arithmetic, and remaining numeric
head records follow the [shared DATA rules](lossless.md#2-data-chunk).
Standalone lab research bank bit 7 is not allocated in conforming builds. No
record-63 model switching is introduced for standalone numeric images; its main
records remain kind 59 with mandatory `unit_id` followed directly by the
selected group coder or stripe entropy.

Writer tile policy is non-normative (see [encoder guidance](encoder.md)).
Legacy head records `10` and `12` are `Corrupt`, and `37` is an unknown odd
record (`Unsupported`). Directory placement is common to all payloads and is
not a numeric model record. Numeric root models belong to setup rather than
separate directory entries. A numeric directory's main entries use role 0 and
follow each tile's complete group schedule. Ignorable even objects may occur
before/between tiles or between their children, without advancing that
schedule; their ordinal is global among ignorable objects.

The semantic setup is the three spatial integers, the complete immutable
numeric head, and any `scoped_checks` suffix; its outer length and following
placement are not part of those bytes. Directory/padding bytes have separate
index/input/work admission rather than inflating the semantic header budget.

#### 2.1.1 Unified Adaptive rANS Models (Feature 16: `adaptive_models`)

In standalone numeric setup, the numeric head's presence bitfield selects the
available coders and shared dictionary.

| Presence bit | Mask | Feature bit | Meaning |
|---|---|---|---|
| 2 (`H_NO_RANS`) | `0x04` | — | Removes rANS (requires bit 3 or 6, `lanes = 1`, omits maps and models). |
| 3 (`H_ZSTD_GROUPS`) | `0x08` | 17 (`zstd_groups`) | Enables Zstd filter groups (method 2). |
| 4 (`H_ZSTD_DICT`) | `0x10` | 18 (`zstd_dict`) | Shared Zstd dictionary setup record. |
| 5 (`H_ADAPTIVE_MODELS`) | `0x20` | 16 (`adaptive_models`) | Replaces root slot models with the `AdaptiveModelTable` below. |
| 6 (`H_FAST_LZ`) | `0x40` | 19 (`fast_lz`) | Enables MinLZ and misa77 (methods 3 and 4). |

Presence bit 5 (`H_ADAPTIVE_MODELS`) is invalid in nested numeric heads.
Setting bit 5 requires declaring feature 16 (`adaptive_models`), clearing bit
2 (`H_NO_RANS`), and setting `lanes = 16` whenever any declared model uses
`ClusteredRes` or `NorthOnly`.
Presence bit 7 (`0x80`) and higher, and feature bit 22 and higher, are
unallocated (`Unsupported`).

##### Kind-59 group selector

When either bit 3 or 6 is set, read a [one-byte selector](filters.md).
Zero selects baseline or adaptive rANS when enabled. For filtered groups,
the low three bits name the [compression method](byte-pack.md) and the
upper five bits name the [reversible transform](byte-filters.md).

##### `AdaptiveModelTable` setup grammar

When bit 5 (`H_ADAPTIVE_MODELS`) is set, [channel maps](lossless.md#21-channel-maps), palette (bit 0), and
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
| `P_NSUM_STD` | `NeighbourSum (0)` | `10` | `4` | `Base7 (0)` | `SetupImmutable (0)` | `allow_runs=1`, `direct_u8=0`, `per_slot_predictors=0`; header `(k, m, rk, rm)` validated against `max_depth` (`kv = min(max(k, m), max_depth)`, `rk = max(kv, m)`, `rm = m`); each slot then derives its own clamped scheme `TokenCfg(k, m, slot_bits)`, `ctx_shift = 0` for `slot_bits <= 16`, `cross = cross_channel && (1 <= s < color_slots)`, and reads all **4** exact frequency tables even if `ctx_map` omits some | All coded depths `1..=32` (including 64-bit hi/lo split); `inter` **supported** (subject to the same inter eligibility gate as baseline: forbids reference predictors for palette, adaptive color, 64-bit wide, and bounded stripes). |
| `P_CRES_L9` | `ClusteredRes (1)` | `9` | `16` | `Mod10 (1)` | `SetupImmutable (0)` | `allow_runs=1`, `cross_channel=(color_slots>=3)`, `direct_u8=0`, `per_slot_predictors=1`, `k∈{3,4,5}, m=2, rk=k, rm=2`; `ctx_shift=0` (U8) or `ctx_shift∈0..=15` (U16/F16; `16..=24` **Unsupported**) | Exact identity U8, U16, or F16 Gray/RGB/RGBA, including RGBA with 3 full identity color slots and a zero-bit `MapMode::Const` alpha in range (`0..=255` or `0..=65535`, 3 coded streams); `U32`/`F32`/wider **Unsupported**; `inter` **Unsupported**. |
| `P_NCTX_U8` | `NorthOnly (2)` | `9` | `4` | `Nctx5 (2)` | `InlinePerGroup (1)` | `allow_runs=0`, `cross_channel=0`, `direct_u8=1`, `per_slot_predictors=1`, `thresh_mode=0`; admits `allow_const_slot ∈ {0, 1}` | Exact identity U8 Gray/RGB/RGBA, reusing the same layout predicate as `P_CRES_L9` (including RGBA with 3 full identity color slots and a zero-bit `MapMode::Const` alpha in `0..=255`, reading 3 streams independent of inline `slot_mode`); `inter` **Unsupported**. |
| `P_NCTX_U16` | `NorthOnly (2)` | `9` | `4` | `Nctx5 (2)` | `InlinePerGroup (1)` | `allow_runs=0`, `cross_channel=0`, `direct_u8=0`, `per_slot_predictors=1`, `k=4, m=2` (64 tokens), `thresh_mode=0`; admits `allow_const_slot ∈ {0, 1}` | Exact identity U16/F16 Gray/RGB/RGBA, reusing the same layout predicate as `P_CRES_L9` (including zero-bit `MapMode::Const` alpha in `0..=65535`, reading 3 streams independent of inline `slot_mode`); `U32`/`F32`/wider **Unsupported**; `inter` **Unsupported**. |

##### Unified canonical predictor numbering, `ClusteredRes` & `NorthOnly` contexts

All profiles share one canonical predictor ID table (`0..=9`) for `D`-bit
unsigned samples (`D ∈ {8, 16}` for `Mod10`/`Nctx5`; lane-local borders
`W = N, NW = N` at `lx = 0`, `NE = N` at `lx + 1 = w_l`, and row 0 using `P_W`
with `W = 0` at `lx = 0`):

- `0 = W`, `1 = N`,
- `2 = AvgWN = (u32(W) + u32(N)) >> 1` (**widened sum before halving** — e.g. averaging `255` and `255` gives `255`, never wraps before shift),
- `3 = MED`, `4 = Grad = (W + N - NW) mod 2^D`, `5 = Paeth`,
- `6 = AvgWNe = (u32(W) + u32(NE)) >> 1` (**widened sum before halving**),
- `7 = ClampedGradMod = (W + clamp(dn - dnw, min(0, dn, dne), max(0, dn, dne))) mod 2^D`
  where `dn = (N - W) as signed_D`, `dnw = (NW - W) as signed_D`, `dne = (NE - W) as signed_D`,
  and `dn - dnw` saturates in `i8` (for `D = 8`) or `i16` (for `D = 16`),
- `8 = AvgNNeMod = (N + (((NE - N) as signed_D) >> 1)) mod 2^D` (arithmetic shift),
- `9 = Planar3Mod = (W + (((3 * i32(dn) - 2 * i32(dnw) + 2) >> 2) truncated to D bits)) mod 2^D`.

`Base7` admits `0..=6` (and reuses `7 = Ref`, `8 = RefW`, `9 = RefN`
exclusively when `inter == true` on an inter-eligible `P_NSUM_STD` stripe);
`Mod10` admits `0..=9`; `Nctx5` admits `{0, 1, 2, 3, 7}` directly without
remapping. Any predictor ID outside the model's admitted set is `Corrupt`.

For **`P_CRES_L9`**, each decoded zigzag residual `u` (`0..=255` on U8,
`0..=65535` on U16/F16) is stored in the per-lane 8-bit `Grid3Res` residual
history as `res_ctx8(u, ctx_shift) = min(u >> ctx_shift, 255)` (identity on U8
where `ctx_shift == 0`). Zero-run tokens emit `run_len` exact zeros (`u = 0`,
`res_ctx8 = 0`). At lane step `(lx, dy)` with neighbor history codes
`uw` (`0` if `lx == 0`), `un` (`0` if `dy == 0`), `unw` (`un` if `lx == 0`,
`0` if `dy == 0`), `une` (`un` if `lx + 1 == w_l`, `0` if `dy == 0`, using each
short lane's own `w_l`), and slot-0 history `u_cr` (when `cross_channel` and
slot `s ∈ {1, 2}`):

```text
base_sum = (uw + un) if (lx>0 && dy>0) else (2*uw) if lx>0 else (2*un) if dy>0 else 0
act      = (base_sum << 1) + unw + une
act8     = min(bitlen(act), 7)
cr_bit   = (u_cr > 2) if (cross_channel && s in {1, 2}) else (unw + une > uw + un + 2)
raw_ctx  = (act8 << 3) | (cr_bit << 2) | ((uw & 1) << 1) | (un & 1)   // 0..=63
ctx      = ctx_map[raw_ctx]                                           // 0..nctx
```

For **`P_NCTX_U8` and `P_NCTX_U16`** (NorthOnly), enforce the group geometry
bounds first: `group_width <= 32,768` AND
`ceil(group_width / 16) * 16 * rows * stored_channels <= 2,097,152` (counted
using `stored_channels` even when alpha is `MapMode::Const`; violations are
`Corrupt`). Let `steps = ceil(group_width / 16)`.

- **Padded 16-lane lockstep override:** Unlike baseline rANS, `P_NCTX_*` decodes
  EVERY padded step `x = 0..steps` on ALL **16 lanes** `l = 0..16`, including
  hidden positions past a lane's width `w_l` and completely empty lanes! For
  example, a width-17 row has `steps = 2` (32 lane positions: lanes `0..=7` have
  `w_l = 2`, lane `8` has `w_l = 1`, lanes `9..=15` have `w_l = 0`), so all 15
  hidden positions still decode symbols and advance rANS states in lockstep.
- **Per-step decode order:** First run the token phase across all 16 lanes
  `l = 0..16` (table lookup at `ctx[x][l]`, `M = 512`, `log_m = 9`, renormalize
  from LE16 words when `< 65536`); for `P_NCTX_U16`, next run the extra-bits
  phase across all 16 lanes `l = 0..16` using the 64-token `(k=4, m=2)` hybrid
  integer scheme (`t < 16 => base = t, nb = 0`; else `q = t - 16`,
  `msb = 4 + (q >> 2)`, `nb = msb - 2`, `base = (4 | (q & 3)) << nb`, taking
  `extra = state & ((1 << nb) - 1)`, `state >>= nb`, renormalize,
  `val = base + extra`).
- **Residual semantics override:**
  - `P_NCTX_U8`: decoded 8-bit symbol `r` is a **direct wrapping residual**
    (NO unzigzag: `v = (pred + r) mod 256`; symbol `1` adds `+1`, symbol `255`
    adds `-1`).
  - `P_NCTX_U16`: decoded 16-bit value `u` is **unzigzagged**
    (`d = (u >> 1) ^ -(u & 1)`, `v = (pred + d) mod 65536`; symbol `1` subtracts
    `1`).
- **NorthOnly context equation:** Initialize `ctx[0..steps][0..16] = 0` for
  row `0`. After decoding row `y`, store its raw decoded values (`r` for U8,
  `u` including extras for U16) in `north[0..steps][0..16]`. For row `y + 1`,
  compute `ctx[x][l]` for each `x = 0..steps`, `l = 0..16` by clamping `x - 1`
  to `0` and `x + 1` to `steps - 1` (the **padded step array**, not `w_l`):
  - `activity(r) = abs(r as i8)` (`0..=128`) for `P_NCTX_U8`;
    `activity(u) = u` (`0..=65535`) for `P_NCTX_U16`.
  - `A = activity(north[max(x,1)-1][l]) + 2 * activity(north[x][l]) + activity(north[min(x+1, steps-1)][l])`.
  - `ctx[x][l] = (A > t0) + (A > t1) + (A > t2)` (count of thresholds strictly
    below `A`, using `[0, 6, 24]` for U8 and `[16, 128, 1024]` for U16/F16).

##### Transform order & family dispatch summary

- **`P_NSUM_STD`** matches baseline rANS: `decor ∈ {1, 2, 3}` is **residual-domain**
  decorrelation undone BEFORE spatial prediction (`lossless.md` §4 step 2);
  `decor = 4` (`DECOR_ADAPT_PIX`) uses the exact [adaptive color lifting](lossless.md#241-adaptive-color-stripes-feature-adaptive_color)
  (`AdaptWeights` for `active` lanes, pixel-domain inverse after spatial prediction).
- **`P_CRES_L9` and `P_NCTX_*`**: `decor = 1` (`SubGreen`) is **pixel-domain**
  (`[G, R - G, B - G (, A)]`): predict and reconstruct each transformed slot
  first, then compute `R = (R_sub + G) mod 2^D`, `B = (B_sub + G) mod 2^D`.
  `decor = 4` (`DECOR_ADAPT_PIX`) is allowed on 8-bit 3+-channel exact intra
  groups (`AdaptWeights` for `active` lanes, pixel-domain inverse after
  prediction).

| Family | Tables | Lanes decoded | Runs | Residual sign | `decor=1` domain | End check |
|---|---|---|---|---|---|---|
| Baseline rANS | Setup bit stream (`0..=max(ctx_map)`) | `active` only, skip hidden | Yes | Unzigzag | Residual | Overread / unfinished run only |
| `P_NSUM_STD` | Setup `freq` (all 4, `M=1024`) | `active` only, skip hidden | Yes | Unzigzag | Residual | Exact words + all states `65536` |
| `P_CRES_L9` | Setup `freq` (all 16, `M=512`) | `active` only, skip hidden | Yes | Unzigzag | Pixel SubGreen | Exact words + all states `65536` |
| `P_NCTX_U8` | Inline `freq` (4, `M=512`, `<=16 KiB`) | **All 16 lanes**, all `steps` | No | **Direct wrapping u8** | Pixel SubGreen | Exact words + all 16 states `65536` |
| `P_NCTX_U16` | Inline `freq` (4, `M=512`, `<=16 KiB`) | **All 16 lanes**, all `steps` | No | Unzigzag (`k=4,m=2`) | Pixel SubGreen | Exact words + all 16 states `65536` |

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
enables special stripes (`decor ∈ {0x80, 0x81, 0x83, 0x84}`: palette or
template palette stripes), special stripes must select canonical `model_id == 0` on all
slots (`Corrupt` otherwise) and follow their stripe grammar starting at
`decor`.

Otherwise, the group continues with `decor: u8` (`0` = None; `1..=3` on
`P_NSUM_STD`; `1` = pixel-domain SubGreen on `P_CRES_L9` and
`P_NCTX_*`; `4` = `DECOR_ADAPT_PIX`, strictly requiring feature 15
`adaptive_color`, **8-bit** 3+-channel color slots, and `!inter` — `Corrupt`
on U16/F16 — followed by `AdaptWeights` for `active` lanes per
[lossless §2.4.1](lossless.md#241-adaptive-color-stripes-feature-adaptive_color))
and the profile payload:

- **`P_NSUM_STD`**: `ceil(rows / 2)` nibble-packed shared row predictors (low
  nibble first, unused high nibble MUST be 0; row 0 in `{0}` or `{0, 7}` when
  inter-eligible), then for each slot: `active` LE `u32` initial rANS states
  (`>= 65536`), `word_count: uvarint`, and `word_count` LE `u16` words.
- **`P_CRES_L9`**: for each coded slot: `ceil((rows - 1) / 2)`
  nibble-packed `Mod10` predictors for rows `1..rows` (row 0 implicit `P_W`,
  unused high nibble MUST be 0), `active` LE `u32` initial states (`>= 65536`),
  `word_count: uvarint`, and `word_count` LE `u16` words.
- **`P_NCTX_U8` / `P_NCTX_U16`**: for each coded slot (`3` streams when RGBA
  has a zero-bit `Const` alpha): when `allow_const_slot == 1`,
  `slot_mode: u8` (`0` = constant **coded slot value** `u8` for U8 or `u16 LE`
  for U16/F16 — stored in the slot's post-order-map, pre-inverse-decorrelation
  domain, i.e. before pixel-domain `SubGreen` inverse and before `f16_order`
  inverse, skipping predictors, tables, and rANS stream; `1` = coded;
  `2..=255` = `Corrupt`). For each coded slot: `ceil((rows - 1) / 2)`
  nibble-packed `Nctx5` predictors for rows `1..rows` (row 0 implicit `P_W`,
  unused high nibble MUST be 0), four inline `freq` tables (`M = 512`, context
  0 must be populated, cumulative inline table wire bytes across all coded slots
  in the group `<= 16,384` bytes), **16** LE `u32` initial states (`>= 65536`,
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
