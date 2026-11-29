# V4 decoder and lossless screenshot evidence

The baseline is `d72a12c`. The verified codec revision is `3c6f6665`. The
encoder uses the same V4 wire grammar, and `v3` now enables the legacy reader
and writer explicitly. The handoff's pre-fix feature matrix passed 528 cells.
The current source also passed the default, `v3`, `lab` and `lab,v3` all-target
Clippy checks, and both archive Clippy configurations.

## WebAssembly packages

Sizes are bytes at Brotli quality 11. Explorer strict and relaxed SIMD both
pass the V4-only baseline code-generation check. The scratch accounting adds
43 instructions to the checked `parsed_into` boundary in each package. The
other checked instruction signatures agree with the preceding SIMD revision.

| Package | Baseline | Current |
| --- | ---: | ---: |
| Still polyfill | 256,195 | 211,889 |
| Animation polyfill | 282,770 | 232,302 |
| Full SIMD | 626,625 | 546,941 |
| Explorer SIMD | 386,258 | 360,306 |
| Explorer relaxed SIMD | | 360,454 |

## Decoder instruction counts

`cargo bench --locked -p imij --bench cg_decode -- --baseline=main_before`
compares the 21 one-thread whole-image, stream and reader fixtures. All 21
retired-instruction counts decreased. Five 64 × 64 cases had higher modeled
cycle counts, with the largest increase at 0.35%. These are Callgrind cache
simulation results. ARM64 correctness ran under QEMU.

| Selected fixture | Instructions | Estimated cycles |
| --- | ---: | ---: |
| Whole image, SplitHuf XYB Q85 | −23.13% | −25.69% |
| Whole image, RunLevel XYB Q85 | −11.28% | −16.09% |
| Whole image, RunLevel YCoCg Q85 | −17.12% | −22.66% |
| Whole image, lossless | −0.66% | −1.29% |
| Row stream, lossless | −4.55% | −6.63% |
| Row stream, Compact XYB Q50 | −19.71% | −26.72% |
| Reader, Compact XYB Q50 | −15.95% | −21.74% |

## Lossless cohort at effort 7.5

All 45 outputs reproduced every source pixel at one and eight threads. Every
file saved bytes or tied. The sums below group all cohort rows by source class.

| Cohort | Images | PNG bytes | Baseline IMI bytes | Current IMI bytes | IMI change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web screenshots | 20 | 5,472,063 | 5,566,377 | 5,026,424 | −9.70% |
| Mobile screenshots | 17 | 17,339,258 | 13,812,862 | 13,681,196 | −0.95% |
| Plots | 4 | 1,137,717 | 1,928,245 | 1,927,578 | −0.03% |
| Photographs | 4 | 43,896,900 | 30,725,999 | 30,725,999 | 0.00% |
| Total | 45 | 67,845,938 | 52,033,483 | 51,361,197 | −1.29% |

The largest byte savings included `18231` (573,627 to 342,036), `18415`
(225,934 to 157,882), and `18114` (245,174 to 172,673). In the uncontrolled
wall-clock measurements, the sum of per-file best-of-five times for the 44
shared timing rows rose from 372.86 to 425.85 ms at one thread and from 81.18
to 101.83 ms at eight threads. Layout-randomized A/A and native ARM timings
remain open for this cohort. These values describe the observed runs.

All PNG rows in the following three cases use filter 0. Recompressing the
same inflated scanlines with zlib at level 9 and memory level 9 shows how much
the Deflate dictionary contributes beyond run-only matching.

| Image | IMI bytes | PNG bytes | zlib default bytes | zlib `Z_RLE` bytes |
| --- | ---: | ---: | ---: | ---: |
| `18276` | 40,366 | 21,944 | 23,117 | 47,306 |
| `18217` | 189,724 | 75,044 | 84,943 | 944,453 |
| `17058` | 862,986 | 441,966 | 458,003 | 1,982,087 |
