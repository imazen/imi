# IMI V4 Lossless Multi-Domain LOO Ablation & 3-Way Hybrid Audit

- **Date / Host:** 2026-12-02 | AMD Ryzen 9 5900XT (16c/32t Zen 3 AVX2), `run-heavy --mem 24G` (`513s`, peak RSS `4.12 GiB`)
- **Codebase:** `imij` at `902e47a8` (lossless identical to `d6b8f9e0`, features `lab-zstd,lab-zenzstd`), read-only (`.workongoing` held by the study lead)
- **Corpus:** `220` images (`448.56 MP`), **100% `bucket == "train"`** (zero `validate`/`test`), `14/14` manifest SHA-256 verified, **100% bit-exact** `zenzstd` decode roundtrip verified across every encoded output
- **Artifacts:** Harness `~/tmp/imi-ablation-20261202`, raw JSON `~/tmp/imi-ablation-20261202/results.json`, run log `~/tmp/imi-ablation-full2.log`

---

## 1. Prominent Surprise Regressions & Bugs Found

### 1.1 CRITICAL Encoder Failure: `512×512 Rgba/F16` (`WindowLog(21)` vs `FILTER_LIMIT`)
- **Failure:** `encode_lossless_hybrid_zstd` failed on `f16_07_hud_glow_rgba_512` (`512×512 Rgba/F16`) with `Err(Corrupt("experimental LZ Zstd frame"))`.
- **Cause:** `imij/src/quick/lz.rs:38` caps groups by pixels (`FILTER_LIMIT = 524,288 px`), while `imij/src/quick/lz/zstd_group.rs:169–181` sets `WindowLog(21)` (`2 MiB`) and `imij/src/quick/lz/zstd_group.rs:237` mandates `Single_Segment_Flag` (`(desc & 0x3c) == 0x20`). `512² Rgba/F16` `Wide16Split` is `128 + 2,097,152 = 2,097,280 B` (`128 B > 2 MiB`), so `libzstd` drops `Single_Segment_Flag` and `imij` rejects its own frame.
- **Blast radius:** Any group `> 2 MiB` raw (`Rgba16/F16 >= 262,144 px`, `Rgb16/F16 >= 349,525 px`, `Rgba8` at `524,288 px`).
- **Fix:** Cap groups by uncompressed bytes (`<= 2 MiB - 4 KiB`), or raise `WindowLog(23)` (`8 MiB`).

### 1.2 Size Regressions (`> +0.1%` vs Baseline V4 `e7.5`) — 3 Distinct Bugs
Ten images regressed `> +0.1%` in at least one preset (`7` in Balanced, `6` in Compact, `9` in Max):

| Image (Cohort / Format) | Base → Bal (`Δ%`) | Presets > +0.1% / Root Bug |
|---|---|---|
| `c1_11400_11464` (C1 `512² Rgb8`) | `345,558` → `-0.314%` | Comp `+0.402%` (`+1,388 B`) — **Bug A** |
| `c1_12000_12022` (C1 `512² Rgb8`) | `151,169` → `+0.148%` | C `+0.728%`, B `+0.148%`, M `+0.253%` — **Bug A** |
| `c1_13000_13012` (C1 `512² Rgb8`) | `219,990` → `+0.000%` | Max `+0.573%` (`+1,260 B`) — **Bug A** |
| `c3_pngimg_armour` (C3 `437×1777 Rgba8`) | `365,447` → `+0.000%` | Max `+0.433%` (`+1,582 B`) — **Bug A** |
| `c3_game_Flinthook` (C3 `800² Rgb8`) | `20,179` → `+1.065%` | All `+1.065%` (`+215 B`) — **Bug B** |
| `c3_tex_!pkf_water1` (C3 `128² Rgb8`) | `14,203` → `+0.683%` | All `+0.683%` (`+97 B`) — **Bug B** |
| `c3_tex_pkf_wall2g` (C3 `256² Rgb8`) | `52,688` → `+0.681%` | All `+0.681%` (`+359 B`) — **Bug B** |
| `c3_tex_pkw_wall06e` (C3 `256² Rgb8`) | `61,909` → `+0.296%` | All `+0.296%` (`+183 B`) — **Bug B** |
| `c4_u16_gray_g04n0g16` (C4 `32² Gray16`) | `344` → `+0.581%` | All `+0.581%` (`+2 B`) — **Bug C** |
| `c4_u16_rgb_basn2c16` (C4 `32² Rgb16`) | `222` → `+1.351%` | All `+1.351%` (`+3 B`) — **Bug C** |

- **Bug A (`imij/src/rans_ctx_lab.rs:4934`):** `if imi_wins > 0 || best_file.is_none()` skips Candidate C (`imi_only`) when `imi_wins == 0`, even if `rans_hdr_blob` exceeds Baseline V4. **Fix:** Always compare against `baseline_v4`.
- **Bug B (`imij/src/rans_ctx_lab.rs:4766–4831` + `KIND_GLOBAL_PALETTE_ROW_MIX`):** `emit_imi_zstd` skips baseline fallback when `z_indices` is non-empty, AND `KIND_GLOBAL_PALETTE_ROW_MIX` wins per-group without amortizing shared `H_ZSTD_DICT_LAB` palette header (`~200–770 B`). Ablating it fixed all 4 C3 regressions (`Flinthook` `-470 B`, `pkf_wall2g` `-359 B`, `pkw_wall06e` `-183 B`, `!pkf_water1` `-97 B`). **Fix:** Guard `emit_imi_zstd <= baseline_v4` + amortize global palette header.
- **Bug C (`imij/src/quick/lz.rs:603–698`):** U16/F16 `encode_lossless_hybrid_zstd` keeps `H_HYBRID_ZSTD_LAB` when `zstd_wins == 0` (`+1 B/stripe` + header: `g04n0g16` `+2 B`, `11064` `+33 B`), and compares estimates without outer header length (`basn2c16` `+3 B`). **Fix:** Return `baseline_v4` if `zstd_wins == 0` or `final.len() >= baseline_v4.len()`.

### 1.3 `zenzstd` Decode Time Regressions (`> +20%` vs Baseline V4)
Measured with `zenbench` (24 interleaved rounds, Zen 3 AVX2, `lab-zenzstd`). Four witnesses exceeded `+20%`:
- **`c3_rgba_alpha_sprite`** (`plant_60`, `1024×918 Rgba8`, `40.1%` non-opaque α, `3way`, `0/15` Zstd): Comp `+40.9%` 1t / `+31.4%` 8t; Bal **`+30.7%` 1t** (`4.01→5.24 ms`, `179.5 MP/s`) / **`+23.4%` 8t** (`-1.51%` sz); Max `+35.9%` 1t / `+29.1%` 8t. **Cause:** 4-slot rANS V2 (`64 KiB` > `32 KiB` L1d) + no 4-ch SIMD `decode_row4`.
- **`c1_macro_12mp`** (`11498`, `2773×3709 Rgb8` = `10.3 MP` macro flowers, `3way`, `0/58` Zstd): Comp `+24.3%` 1t / `+21.0%` 8t; Bal **`+20.1%` 1t** (`39.40→47.32 ms`, `217.3 MP/s`) / **`+21.4%` 8t** (`-4.14%` sz); Max `+24.8%` 1t / `+24.0%` 8t. **Cause:** `-4.14%` ratio win puts almost all 58 stripes in rANS V2.
- **`c1_photo_12mp`** (`11000`, `4032×3024 Rgb8`): Comp (`+8.5%` 1t) & Bal (`+13.2%` 1t / `+11.9%` 8t) pass; **Max** hits **`+30.1%` 1t / `+25.4%` 8t** (`32 KiB/slot` L1d thrash + `0‰` bias).
- **`c3_rgba_web_ui`** (`news.ycombinator.com`, `1325×1450` opaque `Rgba8`, `imi+zstd`, `20/23` Zstd): Bal `+19.6%` 1t (`3.00→3.58 ms`) and **`+20.9%` 8t** (Comp/Max `+24.0%/+24.3%` 8t) for `-6.95%` sz (`zenzstd` trails Baseline's `641 MP/s` palette path).
- **U16/F16 3-Way Gap:** `encode_lossless_hybrid_rans_ctx_zstd` rejects U16/F16 (`InvalidInput`); U16/F16 only have 2-way Zstd (`-0.02%` on C4).

---

## 2. Bucket-3 Keep/Ablate Verdict & Surviving Filter List

**Rule:** Keep a Bucket-3 candidate iff Hybrid V4 Balanced LOO loss is `>= 0.05%` on ANY cohort **OR** `>= 0.25%` on `>= 3` images in any cohort (`219` valid Hybrid images).

| Candidate (Bucket 3 / Dict) | HybB Wins & Max Cohort LOO | `>=0.25%` Imgs & Verdict |
|---|---|---|
| `KIND_BLOCK2D_ZSTD` | `70g / 13i` · C2 `+0.0253%` (`+16,129 B` all) | **C2: `5` imgs** (`+7.18%` top), C3: `1` → **KEEP** |
| `KIND_CROSS_ROWMIX` (fitted `!=0`) | `0g / 0i` · C3 `-0.0072%` (`-516 B` all) | `0` imgs (subsumed by rANS V2) → **ABLATE** |
| `KIND_ROW_INTERLEAVED_ROWMIX` | `10g / 2i` · C2 `-0.0003%` (`-186 B` all) | `0` imgs (max `+0.08%`, `-85 KB` Pure) → **ABLATE** |
| `KIND_SG_GRAD_PLANES` | `7g / 4i` · C2 `+0.0079%` (`+4,278 B` all) | C2: `1` img (`18221` `+0.78%`) → **ABLATE** |
| `KIND_PALETTE_BYTE` | `2g / 2i` · C2 `+0.0078%` (`+4,198 B` all) | C2: `1` img (`imac_g3` `+0.78%`) → **ABLATE** |
| `KIND_PALETTE_ROW_XOR` | `45g / 10i` · C2 `+0.0031%` (`+1,669 B` all) | C2: `1` img (`17063` `+0.74%`) → **ABLATE** |
| `H_ZSTD_DICT` (shared dict) | `9i` · **C2 `+0.0816%`** (`+44,132 B` all) | **C2: `7` imgs** (`+6.61%` top) → **KEEP** |

### Exact Surviving Filter List (After Bucket-3 Ablation)
- **Ablated (`5` Bucket-3 kinds):** `KIND_CROSS_ROWMIX_PLANES (coeffs!=0)`, `KIND_ROW_INTERLEAVED_ROWMIX`, `KIND_SG_GRAD_PLANES`, `KIND_PALETTE_BYTE`, `KIND_PALETTE_ROW_XOR`.
- **Surviving RGB8 (`10` kinds + `H_ZSTD_DICT`):**
  - **MVPs:** `KIND_PACKED_ROWMIX` (`+347 KB` HybB, `19` C2 + `5` C3 imgs `>=0.25%`), `H_ZSTD_DICT` (`+44 KB`, `7` C2), `KIND_PALETTE_PACKED` (`+21 KB`, `7` C2), `KIND_BLOCK2D_ZSTD` (`+16 KB`, `5` C2 + `1` C3), `KIND_RAW_PLANES` (`+16 KB`, `6` C2 + `2` C3), `KIND_PACKED_ROWMIX6` (`+10.5 KB`, `3` C2), `KIND_PALETTE_ROW_MIX` (`+1.3 KB`, `7` C3 up to `+5.01%`).
  - **Flagged weak core (follow-up pruning audit):** `KIND_SG_ROWMIX_PLANES` (`1g/1i` `+6 B` HybB, `-4.4 KB` Pure — redundant with `RowMix6`); `KIND_CROSS_ROWMIX (coeffs==0)` (`3g/3i` `-202 B` HybB — dropping it removes `KIND_CROSS_ROWMIX` completely); `KIND_SG_SUB_PLANES` (`2g/2i` `+2.7 KB`, `1` C2); `KIND_SG_ROWMIX6_PLANES` (`+6.11 MB` Pure, only `17g/10i` `+1.8 KB` HybB — skip in Hybrid screening?); `KIND_GLOBAL_PALETTE_ROW_MIX` (net `-1,109 B` via Bug B — fix amortization or drop); `KIND_PACKED_ROWMIX (up)` (`+10 B`, zero wire cost — optional search trim).
- **Surviving Gray8 / RGBA8 / Wide16 (`8` kinds):**
  - **Gray8 (`2`):** `KIND_GRAY8_RAW`, `KIND_GRAY8_ROWMIX` (fix L1-vs-L15 TIFF mismatch).
  - **RGBA8 (`4`):** `RGBA_SUB_OPAQUE_RGB` (`+49 KB`, `+0.688%` C3), `RGBA_SUB_PACKED_ROWMIX` (`sg=1`/`0`, `+2.7 KB`, `6` C3), `RGBA_SUB_4PLANE_ROWMIX` (`+1.1 KB`), `RGBA_SUB_PALETTE` (`+12 B`).
  - **Wide16 (`2`):** `WIDE16_SPLIT (sg16=0)` (`+7.3 KB`, `5` C4 up to `+200.9%`), `WIDE16_SPLIT (sg16=1)` (`+5.72 MB` Pure C4, `-33 B` HybB).

---

## 3. Methodology, Corpus & Parity Verification

- **C1 Camera/Macro (`90` imgs, `255.97 MP`):** `80` `png-srgb.tsv` (`bucket == "train"`, all 9 folders `11000..13300`, `16` in `11400-lilith-nature` macro/foliage) + `10` `jxl-p3.tsv` (`bucket == "train"`, `colour == "display-p3"`, distinct IDs, `zenjxl-decoder`), deterministically center-cropped across `512²`, `1 MP`, `4 MP`, and native up to `12 MP`.
- **C2 UI/Docs/Scans (`50` imgs, `148.19 MP`):** `40` `png-srgb.tsv` (`bucket == "train"`, all 12 folders `15000..19226`) + all `10` `gb82-sc` PNGs.
- **C3 Icons/Alpha/PixelArt/Textures (`45` imgs, `16.08 MP`, `20/45` non-opaque RGBA8):** `12` small icons (`8` `icon_64`, `2` `pngsuite` `32²` RGBA8, `2` `textures_pk <=64²`), `13` non-opaque/UI sprites (`4` `icon_512` [2@512, 2@256], `4` `textures_plants`, `3` `pngimg`, `2` `screenshot_web`), `10` `screenshot_game`, `10` `textures_pk` (`128..256`). Actual alpha channels strictly preserved.
- **C4 Gray8/U16/F16 (`35` imgs, `28.31 MP`):** `9` `Gray8` (`3` TIFF + `3` pngsuite + `3` real multi-MP `imazen-26` train grayscale patent rescans up to `2479×3230`), `18` `U16` (`4 Gray16`, `4 Rgba16`, `10 Rgb16` incl. `8` real `imazen-26` `hdr-pq` 16-bit train photos up to `2048²`), `8` deterministic synthetic `F16` HDR scenes (`512²` & `1024²`, Gray/Rgb/Rgba).
- **Verification:**
  - **Manifest SHA-256:** `14/14` verified (`0` mismatches; `png-srgb.tsv` `pixels_sha256` hashes RGBA8 `[r,g,b,255]`, `jxl-p3.tsv` verified against manifest file SHA-256).
  - **Bit-exact roundtrip:** `100%` passed via `imij::decode_into_threads` (`lab-zenzstd`) on every encoded output (`220` Baseline, `220` Pure Zstd, `194×3` U8 Hybrid, `25` non-error U16/F16 Hybrid).
  - **LOO simulator parity vs unmodified `imij`:** Pure `AutoV3Fast` max diff = **`0 B`** (`0/220` nonzero); Hybrid V4 Balanced max diff = **`1 B`** (`12/220` nonzero, solely 1-byte outer feature-mask varint dropping `Feature::TemplatePalettes` when Zstd replaces template stripes).

---

## 4. 3-Way Hybrid V4 vs Baseline V4 (`effort 7.5`)

U8 images use 3-way `encode_lossless_hybrid_rans_ctx_zstd` (`Compact` 8 KiB, `Balanced` 16 KiB `8‰`, `Max` 32 KiB `0‰`); U16/F16 use 2-way `encode_lossless_hybrid_zstd` (errored `f16_07` counted at baseline `514,354 B`).

| Cohort (`n` / MP) | Baseline V4 / Pure Zstd | Hybrid Comp / Bal / Max |
|---|---|---|
| **C1 Camera/Macro** (`90` / `256.0 MP`) | `183,750,149 B` · Pure `+9.23%` | `-0.88%` / **`-1.64%`** / `-2.06%` |
| **C2 UI/Docs/Scans** (`50` / `148.2 MP`) | `55,850,130 B` · Pure `+8.01%` | `-2.46%` / **`-3.16%`** / `-3.73%` |
| **C3 Icons/Alpha/Px** (`45` / `16.1 MP`) | `7,214,092 B` · Pure `+9.03%` | `-1.15%` / **`-1.29%`** / `-1.46%` |
| **C4 Gray8/U16/F16** (`35` / `28.3 MP`) | `49,614,270 B` · Pure `+14.00%` | `-0.02%` / **`-0.02%`** / `-0.02%` |
| **ALL 220** (`448.6 MP`) | `296,428,641 B` · Pure `+9.79%` | `-1.04%` / **`-1.65%`** / `-2.02%` |

- **Hybrid V4 Balanced branch mix (`220`):** `imi_only`: `72`, `imi+zstd`: `59`, `3way`: `30`, `rans+zstd`: `29`, `fallback_single`: `22`, `compact_zstd`: `6`, `fallback_coarse`: `2`.
- **C1 folder highlights (Balanced / Max):** `jxl-p3/11400-lilith-nature` (`n=5`) **`-8.30%` / `-8.74%`**; `jxl-p3/11000` (`n=2`) `-3.24%`; `jxl-p3/11600` (`n=1`) `-2.38%`; `jxl-p3/11200` (`n=2`) `-2.19%`; `12400-textures` `-2.08%`; `11600-food` `-1.85%`; `11000-general` `-1.73%`; `11400-nature` sRGB (`n=16`) `-1.55%`; `13000-aic` `-1.50%`; `12000-people` `-1.31%`; `11200-interiors` `-0.88%`; `12200-renders` `-0.36%`; `13300-met` `-0.22%`.
- **C2 split (Balanced / Max):** `gb82-sc` (`n=10`) **`-15.27%` / `-15.29%`** (`2,788,619 → 2,362,868 B`); `imazen-26` UI/docs (`n=40`) `-2.52%` / `-3.13%` (`53,061,511 → 51,724,359 B`).
- **C3 sub-cohorts (Balanced):** `pngsuite/rgba8_32` (`2`, 2 alpha) `-26.43%`; `screenshot_web` (`2`, 0 alpha) `-14.30%`; `icon_512` (`4`, 3 alpha) `-11.74%`; `textures_pk_small` (`2`) `-2.86%`; `icon_64` (`8`, 8 alpha) `-1.10%`; `textures_pk` (`10`) `-1.10%`; `textures_plants` (`4`, 4 alpha) `-0.75%`; `screenshot_game` (`10`) `-0.29%`; `pngimg` (`3`, 3 alpha) `-0.03%`.
- **C4 breakdown (Balanced vs Base):** `Gray8` (`9`) `-0.07%` (`-2,185 B`); `U16 Gray16` (`4`) `-0.29%` (`-145 B`); `U16 Rgb16` (`10`) `+0.00%` (`+151 B` tag overhead); `U16 Rgba16` (`4`) **`-26.11%`** (`6,001 → 4,434 B`); `F16 OK` (`7`) `-0.11%` (`-5,955 B`); `F16 Err` (`1`) `Err`.

---

## 5. `zenzstd` Decode Throughput (`1t` & `8t`, 24 Rounds)

### Single-Thread (`1t`) Median Decode Latency & Throughput
| Witness (Dims / Fmt / Branch) | Base 1t (`MP/s`) | HybB 1t (`Δt` / `Δsz`) · C / M `Δt` |
|---|---|---|
| `c1_macro_12mp` (`2773×3709 Rgb8`, `3way`) | `39.40 ms` (`261.0`) | `47.32 ms` (**`+20.1%`** / `-4.14%`) · `+24.3%` / `+24.8%` |
| `c1_photo_12mp` (`4032×3024 Rgb8`, `3way`) | `49.30 ms` (`247.3`) | `55.83 ms` (`+13.2%` / `-0.87%`) · `+8.5%` / **`+30.1%`** |
| `c2_web_ui` (`1440×900 Rgb8`, `imi+zstd`+dict) | `2.79 ms` (`464.2`) | `1.49 ms` (**`-46.5%`** / `-39.40%`) · `-46.2%` / `-46.4%` |
| `c2_plot` (`1024² Rgb8`, `imi_only`) | `3.78 ms` (`277.2`) | `3.79 ms` (`+0.1%` / `+0.00%`) · `+0.1%` / `+0.2%` |
| `c3_rgba_web_ui` (`1325×1450 Rgba8`, `imi+zstd`) | `3.00 ms` (`641.2`) | `3.58 ms` (`+19.6%` / `-6.95%`) · `+19.7%` / `+19.6%` |
| `c3_rgba_alpha_sprite` (`1024×918 Rgba8 40%α`, `3way`) | `4.01 ms` (`234.5`) | `5.24 ms` (**`+30.7%`** / `-1.51%`) · **`+40.9%`** / **`+35.9%`** |
| `c3_rgba_icon_512` (`512² Rgba8 29%α`, `imi+zstd`) | `1.19 ms` (`221.2`) | `1.10 ms` (**`-7.1%`** / `-1.05%`) · `-7.1%` / `-7.1%` |
| `c4_gray8_8mp_scan` (`2479×3230 Gray8`, `imi+zstd`) | `18.85 ms` (`424.9`) | `18.83 ms` (`-0.1%` / `-0.00%`) · `+0.1%` / `-0.1%` |
| `c4_u16_4mp_hdr` (`2048² Rgb16`, `imi+zstd` 2-way) | `24.25 ms` (`172.9`) | `24.34 ms` (`+0.4%` / `+0.00%`) · 2-way |
| `c4_f16_1mp_hdr` (`1024² RgbF16`, `imi+zstd` 2-way) | `5.05 ms` (`207.6`) | `5.05 ms` (`-0.0%` / `+0.00%`) · 2-way |

### Multi-Thread (`8t`) Median Decode Latency & Throughput
| Witness | Base 8t (`MP/s`) | HybB 8t (`Δt`) · C / M `Δt` |
|---|---|---|
| `c1_macro_12mp` | `6.97 ms` (`1474.8`) | `8.47 ms` (**`+21.4%`**) · `+21.0%` / `+24.0%` |
| `c1_photo_12mp` | `9.25 ms` (`1318.2`) | `10.35 ms` (`+11.9%`) · `+6.7%` / **`+25.4%`** |
| `c2_web_ui` | `0.76 ms` (`1706.0`) | `0.51 ms` (**`-32.9%`**, `2541 MP/s`) · `-30.6%` / `-32.5%` |
| `c2_plot` | `0.89 ms` (`1181.5`) | `0.88 ms` (`-0.6%`) · `+0.6%` / `-0.5%` |
| `c3_rgba_web_ui` | `0.68 ms` (`2818.8`) | `0.82 ms` (**`+20.9%`**) · **`+24.0%`** / **`+24.3%`** |
| `c3_rgba_alpha_sprite` | `0.93 ms` (`1014.0`) | `1.14 ms` (**`+23.4%`**) · **`+31.4%`** / **`+29.1%`** |
| `c3_rgba_icon_512` | `0.42 ms` (`625.0`) | `0.42 ms` (`+0.9%`) · `-1.2%` / `-1.2%` |
| `c4_gray8_8mp_scan` | `4.19 ms` (`1911.7`) | `4.11 ms` (`-1.8%`, `1947 MP/s`) · `-3.0%` / `+0.8%` |
| `c4_u16_4mp_hdr` | `4.96 ms` (`846.1`) | `4.89 ms` (`-1.3%`) · 2-way |
| `c4_f16_1mp_hdr` | `1.19 ms` (`881.4`) | `1.19 ms` (`+0.3%`) · 2-way |

---

## 6. Complete Per-Candidate Win Counts & True LOO `Δbytes` (`%`)

Positive `Δ` = file **grows** when candidate is ablated (candidate helps). Negative `Δ` = file **shrinks** when ablated (L1-vs-L15 screening mismatch or Bug B header overhead). Cohort tags: `C1` Camera, `C2` UI/Docs, `C3` Icons/Alpha, `C4` Gray8/U16/F16. `n>=.25` = images with HybB LOO `>= +0.25%`.

### 6.1 RGB8 Palette, Raw & Sub/Grad/Cross Candidates
| Candidate (`[Tag]`) | Pure `AutoV3Fast` (`220`) | Hybrid V4 Balanced (`219` valid) |
|---|---|---|
| `KIND_GLOBAL_PALETTE_ROW_MIX` `[core]` | `11g/3i` · `+245 B` (`+0.0001%`) | `4g/2i` · `-1,109 B` (`-0.0004%`) · C3 `-0.0156%` (`0` `>=.25`, Bug B!) |
| `KIND_PALETTE_PACKED` `[core]` | `254g/31i` · `+35,739 B` (`+0.0110%`) | `245g/24i` · `+20,926 B` (`+0.0072%`) · C2 `234g/21i` `+0.0393%` (**`7`** `>=.25`, top `+4.30%`), C3 `11g/3i` `-0.0046%` |
| `KIND_PALETTE_BYTE` `[B3:ABLATE]` | `11g/4i` · `-112 B` (`-0.0000%`) | `2g/2i` · `+4,198 B` (`+0.0014%`) · C2 `+0.0078%` (`1` `>=.25`: `imac_g3` `+0.78%`) |
| `KIND_PALETTE_ROW_XOR` `[B3:ABLATE]` | `64g/16i` · `+5,590 B` (`+0.0017%`) | `45g/10i` · `+1,669 B` (`+0.0006%`) · C2 `+0.0031%` (`1` `>=.25`: `17063` `+0.74%`) |
| `KIND_PALETTE_ROW_MIX` `[core]` | `64g/24i` · `-18,347 B` (`-0.0056%`) | `14g/14i` · `+1,344 B` (`+0.0005%`) · C2 `3g/3i` `+0.0001%`, C3 `11g/11i` `+0.0184%` (**`7`** `>=.25`, top `+5.01%`) |
| `KIND_RAW_PLANES` `[core]` | `92g/13i` · `+29,758 B` (`+0.0091%`) | `39g/12i` · `+15,739 B` (`+0.0054%`) · C2 `32g/10i` `+0.0247%` (**`6`** `>=.25`, top `+3.15%`), C3 `7g/2i` `+0.0332%` (`2` `>=.25`) |
| `KIND_SG_SUB_PLANES` `[core]` | `33g/15i` · `+33,960 B` (`+0.0104%`) | `2g/2i` · `+2,741 B` (`+0.0009%`) · C2 `+0.0051%` (`1` `>=.25`: `imac_dark` `+0.41%`) |
| `KIND_SG_GRAD_PLANES` `[B3:ABLATE]` | `123g/15i` · `+36,267 B` (`+0.0111%`) | `7g/4i` · `+4,278 B` (`+0.0015%`) · C2 `+0.0079%` (`1` `>=.25`: `18221` `+0.78%`) |
| `KIND_SG_ROWMIX_PLANES` `[core]` | `123g/25i` · `-4,388 B` (`-0.0013%`) | `1g/1i` · `+6 B` (`+0.0000%`) · C2 `+0.0000%` (`0` `>=.25`) |
| `KIND_CROSS_ROWMIX` (`==0` RGB) `[core]` | `24g/8i` · `+4,198 B` (`+0.0013%`) | `3g/3i` · `-202 B` (`-0.0001%`) · C2 `-0.0004%` (`1` `>=.25`: `18100` `+0.25%`) |
| `KIND_CROSS_ROWMIX` (`!=0` fit) `[B3:ABLATE]` | `124g/18i` · `+233,583 B` (`+0.0718%`) | `0g/0i` · `-516 B` (`-0.0002%`) · C3 `-0.0072%` (`0` `>=.25`) |

### 6.2 RGB8 Packed, RowMix6, Block2D & Shared Dict
| Candidate (`[Tag]`) | Pure `AutoV3Fast` (`220`) | Hybrid V4 Balanced (`219` valid) |
|---|---|---|
| `KIND_PACKED_ROWMIX (rowmix)` `[core]` | `46g/22i` · `+15,737 B` (`+0.0048%`) | `15g/9i` · `+2,317 B` (`+0.0008%`) · C1 `3g/1i` (`1`), C2 `10g/6i` (`1`), C3 `2g/2i` (`1`, top `+3.57%`) |
| `KIND_PACKED_ROWMIX (none)` `[core]` | `271g/28i` · `+480,679 B` (`+0.1477%`) | `217g/27i` · **`+328,686 B`** (`+0.1127%`) · **C2 `+0.5517%` (`19` `>=.25`, top `+17.52%`)**, **C3 `+0.4249%` (`4` `>=.25`)** |
| `KIND_PACKED_ROWMIX (up)` `[core]` | `15g/10i` · `+3,601 B` (`+0.0011%`) | `10g/6i` · `+10 B` (`+0.0000%`) · C2 `+0.0000%` (`1` `>=.25`: `17124` `+0.25%`) |
| `KIND_PACKED_ROWMIX (all 5)` `[core]` | `332g/40i` · `+522,604 B` (`+0.1606%`) | `242g/30i` · **`+347,067 B`** (`+0.1190%`) · **C2 `+0.5798%` (`19`, top `+19.20%`)**, **C3 `+0.4531%` (`5`)**, C1 `3g/1i` (`1`) |
| `KIND_ROW_INTERLEAVED_ROWMIX` `[B3:ABLATE]` | `86g/17i` · `-84,839 B` (`-0.0261%`) | `10g/2i` · `-186 B` (`-0.0001%`) · C2 `-0.0003%` (`0` `>=.25`, max `+0.08%`) |
| `KIND_SG_ROWMIX6_PLANES` `[core]` | `3068g/114i` · **`+6,108,004 B`** (`+1.8767%`) | `17g/10i` · `+1,799 B` (`+0.0006%`) · C1 `2g/2i`, C2 `14g/7i` (`1`: `15212` `+0.53%`), C3 `1g/1i` |
| `KIND_PACKED_ROWMIX6` `[core]` | `330g/44i` · `+302,008 B` (`+0.0928%`) | `23g/9i` · `+10,487 B` (`+0.0036%`) · C2 `+0.0194%` (**`3`** `>=.25`, top `+0.70%`) |
| `KIND_BLOCK2D_ZSTD` `[B3:KEEP]` | `63g/13i` · `+7,775 B` (`+0.0024%`) | `70g/13i` · `+16,129 B` (`+0.0055%`) · C1 `1g/1i` `+0.0008%`, **C2 `68g/11i` `+0.0253%` (`5` `>=.25`: `15342` `+7.18%`, `17090` `+0.86%`, `15300` `+0.79%`, `gmessages` `+0.47%`, `codec_wiki` `+0.25%`)**, C3 `1g/1i` `+0.0145%` (`1`: `+0.79%`) |
| `H_ZSTD_DICT` (shared dict) `[core]` | `24i` · `+180,587 B` (`+0.0555%`) | `9i` · **`+44,132 B`** (`+0.0151%`) · **C2 `+0.0816%` (`7` `>=.25`, top `18100` `+6.61%`)** |

### 6.3 Gray8, RGBA8 & Wide16 Sub-Kinds
| Candidate (`[Tag]`) | Pure `AutoV3Fast` (`220`) | Hybrid V4 Balanced (`219` valid) |
|---|---|---|
| `KIND_GRAY8_RAW` `[core]` | `75g/7i` · `+365,685 B` (`+0.1124%`) | `6g/3i` · `+119 B` (`+0.0000%`) · C4 `+0.0002%` (`1` `>=.25`: `f02n0g08` `+35.53%`) |
| `KIND_GRAY8_ROWMIX` `[core]` | `25g/7i` · `-7,065 B` (`-0.0022%`) | `3g/3i` · `-906 B` (`-0.0003%`) · C4 `-0.0018%` (`2` `>=.25` `+21.5%`, `-980 B` L1 mismatch on 1 TIFF) |
| `RGBA_SUB_OPAQUE_RGB` `[core]` | `116g/7i` · `+296,111 B` (`+0.0910%`) | `50g/5i` · **`+48,989 B`** (`+0.0168%`) · **C3 `+0.6880%` (`4` `>=.25`, top `+27.47%`)** |
| `RGBA_SUB_PALETTE` `[core]` | `3g/2i` · `+316 B` (`+0.0001%`) | `1g/1i` · `+12 B` (`+0.0000%`) · C2 `+0.0000%` (`0` `>=.25`, top `+0.03%`) |
| `RGBA_SUB_4PLANE_ROWMIX` `[core]` | `87g/15i` · `+415,738 B` (`+0.1277%`) | `17g/6i` · `+1,113 B` (`+0.0004%`) · C2 `10g/1i` (`1`), C3 `7g/5i` `+0.0057%` (`2`, top `+2.73%`) |
| `RGBA_SUB_PACKED_ROWMIX (sg=0)` `[core]` | `1g/1i` · `-87 B` (`-0.0000%`) | `1g/1i` · `+220 B` (`+0.0001%`) · C3 `+0.0031%` (`1` `>=.25`: `+0.70%`) |
| `RGBA_SUB_PACKED_ROWMIX (sg=1)` `[core]` | `15g/8i` · `+3,038 B` (`+0.0009%`) | `12g/6i` · `+967 B` (`+0.0003%`) · C3 `+0.0136%` (**`4`** `>=.25`, top `+4.37%`) |
| `RGBA_SUB_PACKED_ROWMIX (all)` `[core]` | `16g/8i` · `+19,414 B` (`+0.0060%`) | `13g/7i` · `+2,656 B` (`+0.0009%`) · C3 `+0.0373%` (**`6`** `>=.25`, top `+5.09%`) |
| `WIDE16_SPLIT (sg16=0)` `[core]` | `96g/16i` · `+1,306 B` (`+0.0004%`) | `6g/6i` · `+7,320 B` (`+0.0025%`) · C4 `+0.0148%` (**`5`** `>=.25`, top `f16_04` `+200.87%`) |
| `WIDE16_SPLIT (sg16=1)` `[core]` | `294g/10i` · **`+5,724,851 B`** (`+1.7590%`) | `1g/1i` · `-33 B` (`-0.0000%`) · C4 `-0.0001%` (`0` `>=.25`) |

---

## 7. Prioritized Action Items for `imi` Lead

1. **Fix `WindowLog(21)` vs `FILTER_LIMIT` crash** (`f16_07_hud_glow_rgba_512`) by bounding Zstd groups by uncompressed byte size (`<= 2 MiB - 4 KiB`) or raising `WindowLog(23)`.
2. **Fix all 3 size-regression guards** (`rans_ctx_lab.rs:4934` always compare baseline; `emit_imi_zstd` compare baseline + amortize global palette header; `quick/lz.rs` drop `H_HYBRID_ZSTD_LAB` when `zstd_wins == 0` or larger than baseline). The complete-file guards cover these failure modes. The corpus measurements in this report predate Step 2.
3. **Ablate the 5 dead Bucket-3 candidates** (`KIND_CROSS_ROWMIX` fitted, `KIND_ROW_INTERLEAVED_ROWMIX`, `KIND_SG_GRAD_PLANES`, `KIND_PALETTE_BYTE`, `KIND_PALETTE_ROW_XOR`); **keep `KIND_BLOCK2D_ZSTD` and `H_ZSTD_DICT`**. Consider also pruning `KIND_SG_ROWMIX_PLANES` and `KIND_CROSS_ROWMIX (==0)` to eliminate 2 more wire kinds.
4. **Address RGBA8 & macro decode speed:** Add a 4-channel SIMD rANS V2 row decoder (`decode_row4`) + consider `12–16‰` stripe bias on RGBA8 (since 4-slot rANS tables exceed 32 KiB L1d) so `c3_rgba_alpha_sprite` (`+30.7%` 1t) and `c1_macro_12mp` (`+20.1%` 1t) drop cleanly under `+20%`.
