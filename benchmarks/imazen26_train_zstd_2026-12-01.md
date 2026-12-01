# Zstd on nonphotographic imazen-26 TRAIN

Zstd is a selective speed option for plots and some web screenshots.
Ordinary IMI used fewer pooled bytes and less decode time than the
smallest Zstd variant per image in the primary mixed cohort. The full 2D reconstruction path remains expensive on
12 MP documents and manuscripts. Direct color-plane Zstd provides a
different size/speed trade-off on the smaller plots.

## Cohorts and correctness

Both cohorts contain RGB8 center crops from imazen-26 TRAIN. Every
origin is marked TRAIN in the canonical ID manifest and the family-aware
manifest. Raw sources match the SHA-256 in the canonical codec-corpus
manifest at `f23a8d87`. The primary set
contains 24 distinct origins and families, six per raster size. It
covers web and mobile screenshots, plots, clip art, illustrations,
rendered documents, patent scans and manuscript scans. The largest
crops are from documents and manuscripts, which can contain imagery.
The 32-image replication contains eight new families per web/plot and
512 × 512/1 MP cell, with zero family overlap with the primary cohort.
Seven cross-split images in the preliminary replication were replaced
before timing.

A fixed hash rank selects sources within each quota. Crops use native
pixels with no resize. The 12 MP crops keep their source orientation
(3,000 × 4,000 or 4,000 × 3,000). Tagged images are converted to sRGB.
Untagged images are treated as sRGB. The lab writer needs RGB8, so the
selector excludes nonopaque alpha and wider sample modes. Each
comparison then uses the same stripped sRGB raster. The receipts retain
the coordinates, source IDs, omission reasons, and exact pixel hashes.

## Complete files

Each raster has 51 pixel-exact IMI outputs: ordinary IMI effort 7.5,
40 Huffman/rANS configurations, and ten Zstd configurations. The
writers are the previously qualified source `eda731c6`. The study
times the smallest Huffman, the smallest rANS, the smallest Zstd,
the smallest 2D+Zstd, and the three direct color-plane Zstd controls
after deduplicating labels. Each complete decode cell uses the normal
V4 `decode_into_threads` entry point with a reused RGB8 destination,
24 interleaved rounds and a duplicate ordinary-IMI arm at 1/2/4/8
requested workers. A second run uses zenzstd on the same complete files
for four representative images. The six relinked witnesses use the
same arms under three distinct text layouts. Native encode times
are three interleaved, in-memory, one-worker samples per primary arm.

External size controls on all 24 primary images use cwebp 1.5.0
lossless preset 9, oxipng 10.2.0 effort 6, and JPEG XL Modular effort 7.
The exact pixel oracles are Pillow for PNG/WebP and libjxl for JPEG XL.
External decode timing covers all 18 smaller images plus 12 MP
document 5000 and manuscript 6608. It uses zenwebp and `png` 0.17.16 at one worker, and libjxl
0.11.1 at 1/2/4/8. Optimized grayscale PNG is expanded into the RGB
destination in the timed path. Libjxl returns an owned RGB8 image.
The external encode witness table shows one-worker, file-to-file
times and peak RSS for four cases. The bounded effort-13 spot check
covers the four primary web/plot witnesses and uses the previously
qualified memory-admission override. The initial default-budget
12 MP effort-13 attempt reached the 8 GiB accounting limit and was
stopped. Its artifacts and logs are retained separately.

## Fixed-schedule and profiling method

The probe at source `3a33c67` uses the same full 2D search as the
laboratory writer. For each group it freezes the Huffman-selected
palette, predictors, and initial or learned-price token schedule.
The coder arms share those decisions. The linear arm translates
each selected 2D code back to its exact raster offset and preserves
each match's length and position. Both decoder implementations
report XXH3-128 over the length-prefixed compressed groups, and the
oracles compare every recovered token and every output RGB byte.
Recovering tokens parses the group header and reads the entropy
stream in the frozen table order into a reused buffer. Replaying
uses the real group reconstruction loop and an in-memory symbol
reader. Full-group decode uses the usual reader and reconstruction.
These are distinct executions with different memory access patterns.

Every timing uses a physical-core affinity mask on a Ryzen 9 7900X
and the shared benchmark lock. The timing harness retains resource
observations with thresholds disabled. These are exploratory
medians. Native ARM was unreachable and remains unmeasured.

## Primary cohort by size

| Group | Images | IMI bytes | Smallest Zstd bytes | Zstd vs IMI bytes | Smallest Huff/rANS bytes | Zstd vs Huff/rANS bytes | Zstd smaller vs IMI | Zstd smaller and faster vs IMI at all workers | Zstd/IMI decode at 1/2/4/8t, summed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 6 | 671,064 | 728,707 | +8.6% | 704,835 | +3.4% | 2/6 | 1/6 | 3.63× / 3.72× / 3.32× / 4.03× |
| 1 MP | 6 | 4,254,857 | 4,504,160 | +5.9% | 4,340,728 | +3.8% | 2/6 | 1/6 | 3.26× / 3.21× / 2.76× / 2.84× |
| 4 MP | 6 | 6,843,439 | 7,458,670 | +9.0% | 7,174,574 | +4.0% | 0/6 | 0/6 | 3.86× / 3.62× / 3.54× / 3.20× |
| 12 MP | 6 | 54,315,317 | 61,030,287 | +12.4% | 59,732,626 | +2.2% | 2/6 | 0/6 | 4.84× / 4.62× / 4.39× / 4.32× |

## Replication by class and size

| Group | Images | IMI bytes | Smallest Zstd bytes | Zstd vs IMI bytes | Smallest Huff/rANS bytes | Zstd vs Huff/rANS bytes | Zstd smaller vs IMI | Zstd smaller and faster vs IMI at all workers | Zstd/IMI decode at 1/2/4/8t, summed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| screen-web · 512 × 512 | 8 | 1,251,774 | 1,296,633 | +3.6% | 1,225,070 | +5.8% | 3/8 | 0/8 | 5.28× / 5.18× / 4.57× / 5.50× |
| plot · 512 × 512 | 8 | 578,023 | 294,804 | -49.0% | 278,106 | +6.0% | 7/8 | 1/8 | 1.78× / 1.95× / 1.56× / 1.89× |
| screen-web · 1 MP | 8 | 2,612,855 | 2,752,625 | +5.3% | 2,598,400 | +5.9% | 3/8 | 3/8 | 4.36× / 4.07× / 3.68× / 3.88× |
| plot · 1 MP | 8 | 1,369,911 | 873,877 | -36.2% | 817,509 | +6.9% | 7/8 | 6/8 | 0.78× / 0.78× / 0.71× / 0.78× |

## External controls by size

| Size | Images | IMI bytes | Smallest Zstd bytes | WebP bytes | PNG bytes | JXL e7 bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 6 | 671,064 | 728,707 | 637,276 | 882,292 | 595,580 |
| 1 MP | 6 | 4,254,857 | 4,504,160 | 4,010,538 | 5,339,087 | 3,778,740 |
| 4 MP | 6 | 6,843,439 | 7,458,670 | 6,487,572 | 8,037,647 | 5,507,404 |
| 12 MP | 6 | 54,315,317 | 61,030,287 | 52,665,772 | 70,507,914 | 47,002,047 |

## External decode on matched inputs

| Size | Timed images | IMI 1t sum ms | Zstd 1t sum ms | WebP 1t sum ms | PNG 1t sum ms | libjxl sum ms at 1/2/4/8t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 6 | 3.279 | 11.905 | 8.129 | 3.950 | 162.202 / 89.621 / 49.778 / 48.914 |
| 1 MP | 6 | 18.508 | 60.323 | 50.581 | 18.794 | 833.949 / 429.273 / 229.119 / 158.011 |
| 4 MP | 6 | 44.229 | 170.572 | 119.735 | 42.875 | 1889.103 / 1017.826 / 572.529 / 391.746 |
| 12 MP | 2 | 67.460 | 325.687 | 291.697 | 93.394 | 2909.776 / 1498.737 / 806.151 / 502.651 |

## Native encode by size

| Size | IMI total ms | Smallest Huff/rANS total ms | Smallest Zstd total ms | Zstd direct planes L1 total ms | Zstd direct planes L1 bytes | Direct L1 / IMI bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 288.617 | 89.600 | 279.950 | 25.095 | 1,472,662 | 2.19× |
| 1 MP | 1671.606 | 530.156 | 1065.022 | 98.543 | 7,342,414 | 1.73× |
| 4 MP | 5661.080 | 1641.105 | 3577.179 | 381.475 | 14,189,117 | 2.07× |
| 12 MP | 17625.736 | 5794.817 | 14121.438 | 1344.220 | 113,529,234 | 2.09× |

## Timed alternatives with a size-and-speed win

A row qualifies when a timed Zstd variant fits within ordinary IMI's
bytes and has a lower median at every worker count. The row shows
the smallest Zstd variant meeting these conditions. This uses the
timed shortlist. The size tables above pick the smallest candidate
regardless of speed.

| Cohort | Image | Class | Zstd variant | IMI bytes | Zstd bytes | IMI ms at 1/2/4/8t | Zstd ms at 1/2/4/8t |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| primary | 8190-512 | screen-web | zstd-2d-cross-l15 | 16,464 | 14,262 | 0.408 / 0.273 / 0.235 / 0.224 | 0.314 / 0.238 / 0.182 / 0.172 |
| primary | 7090-1000 | plot | zstd-2d-no-cache-l15 | 83,128 | 66,947 | 3.180 / 1.778 / 1.110 / 0.935 | 1.411 / 0.782 / 0.502 / 0.424 |
| replication | 7038-512 | plot | zstd-planes-l15 | 5,899 | 5,716 | 0.271 / 0.198 / 0.161 / 0.149 | 0.206 / 0.149 / 0.115 / 0.115 |
| replication | 7042-512 | plot | zstd-planes-l15 | 3,425 | 3,197 | 0.237 / 0.169 / 0.142 / 0.143 | 0.195 / 0.144 / 0.111 / 0.118 |
| replication | 7058-512 | plot | zstd-planes-l15 | 219,459 | 133,548 | 0.776 / 0.446 / 0.337 / 0.272 | 0.462 / 0.317 / 0.211 / 0.214 |
| replication | 7114-512 | plot | zstd-2d-no-cache-l15 | 6,762 | 4,024 | 0.345 / 0.238 / 0.202 / 0.188 | 0.265 / 0.200 / 0.152 / 0.149 |
| replication | 7124-512 | plot | zstd-planes-l15 | 3,421 | 2,671 | 0.250 / 0.176 / 0.158 / 0.154 | 0.186 / 0.134 / 0.110 / 0.143 |
| replication | 8454-1000 | screen-web | zstd-2d-cross-l15 | 42,464 | 27,528 | 1.889 / 1.086 / 0.692 / 0.439 | 0.976 / 0.558 / 0.363 / 0.262 |
| replication | 8178-1000 | screen-web | zstd-planes-l15 | 45,777 | 40,871 | 3.449 / 1.910 / 1.214 / 0.690 | 0.818 / 0.441 / 0.289 / 0.256 |
| replication | 8262-1000 | screen-web | zstd-2d-l15 | 16,994 | 16,550 | 0.901 / 0.583 / 0.474 / 0.383 | 0.822 / 0.534 / 0.344 / 0.241 |
| replication | 7104-1000 | plot | zstd-2d-l15 | 138,313 | 112,177 | 2.627 / 1.464 / 1.015 / 0.797 | 2.199 / 1.226 / 0.738 / 0.693 |
| replication | 7074-1000 | plot | zstd-planes-l15 | 68,498 | 54,701 | 5.068 / 2.723 / 1.619 / 1.463 | 0.696 / 0.372 / 0.244 / 0.227 |
| replication | 7088-1000 | plot | zstd-2d-l15 | 95,468 | 75,761 | 2.188 / 1.221 / 0.794 / 0.484 | 1.747 / 0.965 / 0.610 / 0.412 |
| replication | 7092-1000 | plot | zstd-2d-l15 | 125,995 | 100,767 | 2.602 / 1.478 / 0.897 / 0.566 | 2.077 / 1.185 / 0.728 / 0.459 |
| replication | 7118-1000 | plot | zstd-2d-l15 | 53,272 | 53,260 | 1.834 / 1.028 / 0.714 / 0.604 | 1.472 / 0.851 / 0.498 / 0.446 |
| replication | 7054-1000 | plot | zstd-planes-l15 | 757,882 | 457,536 | 3.101 / 1.674 / 1.156 / 0.867 | 1.671 / 0.897 / 0.599 / 0.497 |
| replication | 7108-1000 | plot | zstd-2d-l15 | 79,545 | 46,558 | 1.480 / 0.867 / 0.603 / 0.489 | 1.402 / 0.770 / 0.523 / 0.445 |

## Strict minimum-size wins

| Image | IMI bytes | Best Huff/rANS bytes | Best Zstd bytes |
| --- | ---: | ---: | ---: |
| 7050-512 | 2,041 | 1,268 | 1,252 |
| 8178-1000 | 45,777 | 69,585 | 40,871 |
| 7074-1000 | 68,498 | 60,840 | 54,701 |

## Individual primary and replication results

| Image | Class | IMI bytes | Huff/rANS bytes | Smallest Zstd bytes | IMI ms at 1/2/4/8t | Smallest Zstd ms at 1/2/4/8t |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8190-512 | screen-web | 16,464 | 13,378 | 14,262 | 0.408 / 0.273 / 0.235 / 0.224 | 0.314 / 0.238 / 0.182 / 0.172 |
| 8014-512 | screen-mobile | 166,426 | 175,902 | 185,774 | 0.780 / 0.478 / 0.363 / 0.259 | 3.145 / 1.756 / 1.484 / 1.501 |
| 7050-512 | plot | 2,041 | 1,268 | 1,252 | 0.251 / 0.175 / 0.149 / 0.146 | 0.231 / 0.182 / 0.138 / 0.161 |
| 9068-512 | clipart | 201,360 | 208,311 | 221,247 | 0.767 / 0.447 / 0.317 / 0.227 | 2.854 / 1.806 / 1.147 / 1.130 |
| 5320-512 | document | 279,575 | 296,802 | 297,602 | 0.789 / 0.458 / 0.340 / 0.242 | 5.151 / 3.362 / 2.088 / 1.896 |
| 6022-512 | patent | 5,198 | 9,174 | 8,570 | 0.283 / 0.184 / 0.149 / 0.146 | 0.210 / 0.150 / 0.121 / 0.152 |
| 8216-1000 | screen-web | 306,628 | 263,097 | 279,953 | 3.184 / 1.744 / 1.048 / 0.708 | 4.346 / 2.349 / 1.554 / 0.852 |
| 8030-1000 | screen-mobile | 1,402,648 | 1,443,657 | 1,485,331 | 2.995 / 1.669 / 1.075 / 0.654 | 19.233 / 10.177 / 5.418 / 3.770 |
| 7090-1000 | plot | 83,128 | 62,519 | 66,947 | 3.180 / 1.778 / 1.110 / 0.935 | 1.411 / 0.782 / 0.502 / 0.424 |
| 9152-1000 | illustration | 1,597,319 | 1,725,309 | 1,763,844 | 3.273 / 1.757 / 1.159 / 0.684 | 20.908 / 11.124 / 5.785 / 3.955 |
| 5010-1000 | document | 544,039 | 534,565 | 569,372 | 3.058 / 1.644 / 1.194 / 0.612 | 9.628 / 5.257 / 3.366 / 1.766 |
| 9016-1000 | clipart | 321,095 | 311,581 | 338,713 | 2.818 / 1.544 / 1.047 / 0.546 | 4.797 / 2.834 / 1.707 / 0.983 |
| 5322-2000 | document | 254,913 | 225,646 | 255,152 | 9.409 / 5.300 / 3.267 / 2.092 | 5.147 / 2.870 / 1.569 / 0.942 |
| 5224-2000 | document | 97,357 | 109,530 | 113,225 | 4.372 / 2.825 / 2.079 / 1.708 | 2.464 / 1.237 / 0.739 / 0.662 |
| 5004-2000 | document | 1,104,853 | 1,115,742 | 1,179,248 | 9.718 / 5.220 / 3.026 / 2.222 | 25.470 / 13.496 / 8.440 / 5.414 |
| 6000-2000 | patent | 56,225 | 121,778 | 113,436 | 3.625 / 1.958 / 1.123 / 0.831 | 2.727 / 1.341 / 0.759 / 0.654 |
| 6070-2000 | patent | 2,159,976 | 2,375,848 | 2,327,241 | 7.403 / 3.976 / 2.358 / 1.997 | 60.734 / 31.465 / 19.492 / 14.998 |
| 6622-2000 | manuscript | 3,170,115 | 3,226,030 | 3,470,368 | 9.701 / 5.211 / 3.254 / 1.634 | 74.030 / 38.228 / 22.446 / 10.873 |
| 5000-4000 | document | 6,752,927 | 6,823,701 | 7,122,675 | 31.685 / 16.610 / 10.507 / 5.478 | 127.604 / 66.480 / 40.859 / 21.680 |
| 5026-4000 | document | 1,350,894 | 1,157,423 | 1,288,046 | 19.146 / 10.237 / 6.497 / 3.232 | 29.012 / 15.641 / 9.471 / 4.786 |
| 5036-4000 | document | 3,577,954 | 2,853,860 | 3,129,366 | 27.577 / 16.919 / 9.778 / 5.834 | 53.044 / 28.262 / 17.072 / 8.465 |
| 6608-4000 | manuscript | 6,473,054 | 7,197,667 | 7,261,253 | 35.776 / 18.798 / 11.728 / 5.585 | 198.083 / 101.643 / 60.181 / 27.606 |
| 6600-4000 | manuscript | 13,512,522 | 15,178,669 | 15,221,249 | 34.239 / 18.041 / 11.472 / 7.536 | 228.034 / 116.377 / 69.074 / 46.139 |
| 6604-4000 | manuscript | 22,647,966 | 26,521,306 | 27,007,698 | 33.815 / 18.089 / 11.763 / 5.679 | 246.045 / 127.334 / 74.426 / 35.317 |
| 8134-512 | screen-web | 163,984 | 167,293 | 176,921 | 0.657 / 0.476 / 0.396 / 0.311 | 4.211 / 2.426 / 1.905 / 1.885 |
| 8234-512 | screen-web | 105,473 | 100,648 | 104,315 | 0.632 / 0.398 / 0.334 / 0.285 | 1.931 / 1.146 / 1.171 / 1.153 |
| 8244-512 | screen-web | 201,773 | 200,576 | 219,013 | 0.697 / 0.413 / 0.305 / 0.248 | 4.801 / 3.185 / 1.832 / 1.782 |
| 8150-512 | screen-web | 199,087 | 209,951 | 219,369 | 0.660 / 0.384 / 0.302 / 0.259 | 4.709 / 3.012 / 1.851 / 1.801 |
| 8332-512 | screen-web | 61,720 | 52,583 | 53,851 | 0.571 / 0.346 / 0.275 / 0.212 | 0.902 / 0.491 / 0.483 / 0.480 |
| 8152-512 | screen-web | 171,995 | 139,909 | 149,735 | 0.664 / 0.407 / 0.311 / 0.259 | 2.002 / 1.094 / 1.014 / 1.013 |
| 8104-512 | screen-web | 187,970 | 185,424 | 200,870 | 0.726 / 0.450 / 0.341 / 0.257 | 4.633 / 3.016 / 1.714 / 1.717 |
| 8438-512 | screen-web | 159,772 | 168,686 | 172,559 | 0.604 / 0.410 / 0.336 / 0.284 | 4.351 / 2.642 / 1.894 / 1.808 |
| 7038-512 | plot | 5,899 | 4,417 | 4,766 | 0.271 / 0.198 / 0.161 / 0.149 | 0.276 / 0.216 / 0.151 / 0.157 |
| 7086-512 | plot | 77,131 | 50,413 | 54,174 | 0.765 / 0.454 / 0.328 / 0.230 | 0.833 / 0.551 / 0.352 / 0.365 |
| 7042-512 | plot | 3,425 | 2,300 | 2,493 | 0.237 / 0.169 / 0.142 / 0.143 | 0.236 / 0.187 / 0.134 / 0.136 |
| 7058-512 | plot | 219,459 | 90,452 | 96,004 | 0.776 / 0.446 / 0.337 / 0.272 | 1.290 / 0.855 / 0.516 / 0.520 |
| 7114-512 | plot | 6,762 | 3,752 | 4,024 | 0.345 / 0.238 / 0.202 / 0.188 | 0.265 / 0.200 / 0.152 / 0.149 |
| 7124-512 | plot | 3,421 | 1,817 | 2,057 | 0.250 / 0.176 / 0.158 / 0.154 | 0.235 / 0.184 / 0.135 / 0.165 |
| 7056-512 | plot | 258,979 | 120,758 | 127,073 | 0.799 / 0.449 / 0.358 / 0.215 | 1.615 / 1.047 / 0.683 / 0.643 |
| 7022-512 | plot | 2,947 | 4,197 | 4,213 | 0.504 / 0.304 / 0.245 / 0.230 | 2.279 / 1.507 / 0.888 / 0.849 |
| 8454-1000 | screen-web | 42,464 | 24,569 | 27,528 | 1.889 / 1.086 / 0.692 / 0.439 | 0.976 / 0.558 / 0.363 / 0.262 |
| 8254-1000 | screen-web | 250,076 | 249,942 | 260,448 | 1.878 / 1.099 / 0.680 / 0.597 | 12.980 / 6.718 / 4.166 / 3.469 |
| 8174-1000 | screen-web | 545,078 | 575,765 | 592,396 | 2.275 / 1.310 / 0.851 / 0.768 | 15.438 / 8.301 / 4.959 / 4.572 |
| 8212-1000 | screen-web | 314,564 | 320,869 | 348,445 | 1.839 / 1.037 / 0.698 / 0.475 | 13.400 / 7.080 / 4.266 / 2.455 |
| 8188-1000 | screen-web | 701,109 | 681,188 | 747,148 | 2.584 / 1.472 / 0.918 / 0.558 | 16.542 / 8.932 / 5.212 / 2.954 |
| 8178-1000 | screen-web | 45,777 | 69,585 | 40,871 | 3.449 / 1.910 / 1.214 / 0.690 | 0.818 / 0.441 / 0.289 / 0.256 |
| 8262-1000 | screen-web | 16,994 | 14,370 | 16,550 | 0.901 / 0.583 / 0.474 / 0.383 | 0.822 / 0.534 / 0.344 / 0.241 |
| 8400-1000 | screen-web | 696,793 | 662,112 | 719,239 | 2.612 / 1.433 / 0.887 / 0.802 | 14.979 / 7.846 / 3.982 / 4.073 |
| 7104-1000 | plot | 138,313 | 103,294 | 112,177 | 2.627 / 1.464 / 1.015 / 0.797 | 2.199 / 1.226 / 0.738 / 0.693 |
| 7116-1000 | plot | 50,938 | 46,044 | 51,812 | 1.753 / 1.017 / 0.660 / 0.513 | 1.472 / 0.850 / 0.502 / 0.408 |
| 7074-1000 | plot | 68,498 | 60,840 | 54,701 | 5.068 / 2.723 / 1.619 / 1.463 | 0.696 / 0.372 / 0.244 / 0.227 |
| 7088-1000 | plot | 95,468 | 71,069 | 75,761 | 2.188 / 1.221 / 0.794 / 0.484 | 1.747 / 0.965 / 0.610 / 0.412 |
| 7092-1000 | plot | 125,995 | 91,907 | 100,767 | 2.602 / 1.478 / 0.897 / 0.566 | 2.077 / 1.185 / 0.728 / 0.459 |
| 7118-1000 | plot | 53,272 | 48,047 | 53,260 | 1.834 / 1.028 / 0.714 / 0.604 | 1.472 / 0.851 / 0.498 / 0.446 |
| 7054-1000 | plot | 757,882 | 352,506 | 378,841 | 3.101 / 1.674 / 1.156 / 0.867 | 5.029 / 2.736 / 1.490 / 1.405 |
| 7108-1000 | plot | 79,545 | 43,802 | 46,558 | 1.480 / 0.867 / 0.603 / 0.489 | 1.402 / 0.770 / 0.523 / 0.445 |

## Maximum-effort JPEG XL spot check

| Image | IMI bytes | Smallest native Huff/rANS | Smallest IMI+Zstd | WebP bytes | Optimized PNG bytes | JXL e7 | JXL e13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7050-512 | 2,041 | 1,268 | 1,252 | 456 | 1,003 | 5,748 | 376 |
| 8190-512 | 16,464 | 13,378 | 14,262 | 12,180 | 17,428 | 14,746 | 13,129 |
| 7090-1000 | 83,128 | 62,519 | 66,947 | 42,368 | 92,276 | 67,380 | 49,866 |
| 8216-1000 | 306,628 | 263,097 | 279,953 | 227,276 | 333,271 | 270,861 | 219,568 |

## Frozen schedule at one worker

| Source | Huffman recovery ms | rANS recovery ms | libzstd L1/L15 recovery ms | zenzstd L1/L15 recovery ms | 2D replay ms | 2D full group ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| screen-4000 | 28.489 | 31.247 | 20.562 / 20.618 | 30.521 / 32.157 | 57.312 | 64.322 |
| map-4000 | 76.382 | 90.330 | 53.395 / 54.326 | 84.249 / 85.792 | 117.051 | 136.406 |
| photo-4000 | 108.295 | 114.928 | 78.059 / 77.444 | 118.139 / 118.221 | 162.772 | 190.152 |
| indexed-4000 | 1.646 | 1.971 | 1.112 / 1.059 | 1.573 / 1.408 | 18.426 | 18.974 |
| 8190-512 | 0.100 | 0.140 | 0.060 / 0.062 | 0.094 / 0.095 | 0.270 | 0.304 |
| 8216-1000 | 1.857 | 2.450 | 1.296 / 1.369 | 2.025 / 2.224 | 3.470 | 4.390 |
| 6000-2000 | 1.021 | 1.215 | 0.702 / 0.741 | 1.066 / 1.175 | 4.292 | 4.752 |
| 5000-4000 | 78.345 | 84.472 | 56.440 / 57.266 | 83.443 / 87.597 | 115.189 | 140.025 |
| 6608-4000 | 138.277 | 141.088 | 106.618 / 103.141 | 141.572 / 130.692 | 197.079 | 226.148 |

## Linear versus 2D for identical matches

| Source | Linear bytes | 2D bytes | Linear/2D replay ms | Linear/2D full group ms |
| --- | ---: | ---: | ---: | ---: |
| screen-4000 | 2,598,608 | 2,549,850 | 57.252 / 57.312 | 64.227 / 64.322 |
| map-4000 | 9,107,148 | 9,004,897 | 116.949 / 117.051 | 136.426 / 136.406 |
| photo-4000 | 10,074,503 | 9,799,760 | 161.385 / 162.772 | 189.062 / 190.152 |
| indexed-4000 | 163,668 | 136,085 | 18.418 / 18.426 | 18.996 / 18.974 |
| 8190-512 | 14,871 | 14,278 | 0.272 / 0.270 | 0.302 / 0.304 |
| 8216-1000 | 287,760 | 279,019 | 3.452 / 3.470 | 4.352 / 4.390 |
| 6000-2000 | 168,472 | 139,111 | 4.181 / 4.292 | 4.634 / 4.752 |
| 5000-4000 | 7,577,354 | 7,336,998 | 114.177 / 115.189 | 138.715 / 140.025 |
| 6608-4000 | 8,395,447 | 8,213,853 | 196.726 / 197.079 | 225.433 / 226.148 |

## Relinked exact-file decode ratios

| Source | Zstd variant | 1t Zstd/IMI | 2t Zstd/IMI | 4t Zstd/IMI | 8t Zstd/IMI |
| --- | --- | ---: | ---: | ---: | ---: |
| 8190-512 | zstd-2d-cross-l15 | 0.760–0.771× | 0.869–0.898× | 0.742–0.753× | 0.784–0.798× |
| 7050-512 | zstd-2d-cross-l15 | 0.910–0.914× | 1.030–1.047× | 0.901–0.926× | 1.001–1.120× |
| 7090-1000 | zstd-2d-no-cache-l15 | 0.444–0.449× | 0.444–0.445× | 0.421–0.473× | 0.433–0.448× |
| 5322-2000 | zstd-2d-cross-l15 | 0.553–0.561× | 0.546–0.551× | 0.501–0.516× | 0.444–0.531× |
| 8454-1000 | zstd-2d-cross-l15 | 0.517–0.521× | 0.517–0.519× | 0.505–0.553× | 0.518–0.570× |
| 7074-1000 | zstd-planes-l15 | 0.132–0.139× | 0.136–0.137× | 0.139–0.154× | 0.231–0.257× |

## Libzstd and zenzstd on the same complete files

Each row uses the smallest Zstd file for that image. Times are medians
with the 1/2/4/8-worker budgets. The separate backend binaries can
shift scheduling and code layout, so the frozen one-worker comparison
is the cleaner token-recovery control.

| Image | Variant | Bytes | libzstd ms at 1/2/4/8t | zenzstd ms at 1/2/4/8t |
| --- | --- | ---: | ---: | ---: |
| 8190-512 | zstd-2d-cross-l15 | 14,262 | 0.314 / 0.238 / 0.182 / 0.172 | 0.351 / 0.262 / 0.204 / 0.193 |
| 8216-1000 | zstd-2d-l15 | 279,953 | 4.346 / 2.349 / 1.554 / 0.852 | 5.202 / 2.785 / 1.678 / 0.996 |
| 6000-2000 | zstd-planes-l15 | 113,436 | 2.727 / 1.341 / 0.759 / 0.654 | 3.462 / 1.709 / 1.036 / 0.744 |
| 5000-4000 | zstd-2d-no-cache-l15 | 7,122,675 | 127.604 / 66.480 / 40.859 / 21.680 | 156.980 / 82.635 / 49.566 / 25.470 |

## Entropy payload bytes under the frozen schedule

These byte totals include each native group's header and extra bits.

| Image | Huffman | rANS | Zstd L1 | Zstd L15 | Linear Zstd L15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5000-4000 | 7,202,684 | 6,909,056 | 8,081,761 | 7,336,998 | 7,577,354 |
| 6000-2000 | 134,981 | 128,303 | 141,416 | 139,111 | 168,472 |
| 6608-4000 | 10,301,654 | 7,444,422 | 8,619,137 | 8,213,853 | 8,395,447 |
| 8190-512 | 13,546 | 13,628 | 14,695 | 14,278 | 14,871 |
| 8216-1000 | 265,066 | 262,145 | 296,964 | 279,019 | 287,760 |
| indexed-4000 | 163,686 | 162,512 | 145,681 | 136,085 | 163,668 |
| map-4000 | 9,062,716 | 8,792,945 | 9,438,079 | 9,004,897 | 9,107,148 |
| photo-4000 | 9,650,500 | 9,080,342 | 10,599,994 | 9,799,760 | 10,074,503 |
| screen-4000 | 2,539,591 | 2,377,074 | 2,726,217 | 2,549,850 | 2,598,608 |

## Hardware profile

The full-file profile runs 96 consecutive one-worker public decodes
plus one untimed-oracle decode in the same process. The counters include
process setup. The sample column is the share of userspace-cycle samples
attributed to the native experimental LZ decode symbol. Its inlined
work includes prediction, token handling, history updates and RGB output.

| Image and mode | Cycles (billions) | Instructions (billions) | Native LZ decode sample share |
| --- | ---: | ---: | ---: |
| 5000-4000-imi | 16.610 | 31.471 | 0.00% |
| 5000-4000-zstd-2d-l15 | 68.152 | 243.279 | 78.25% |
| 5000-4000-zstd-planes-l1 | 13.292 | 42.595 | 23.66% |
| screen-4000-imi | 10.971 | 20.795 | 0.00% |
| screen-4000-zstd-2d-l15 | 28.651 | 104.580 | 83.48% |
| screen-4000-zstd-planes-l1 | 6.413 | 20.219 | 44.75% |

## External one-worker encode witnesses

File-to-file wall seconds and peak RSS in KiB.

| Image | WebP s / KiB | PNG s / KiB | JPEG XL e7 s / KiB |
| --- | ---: | ---: | ---: |
| 5000-4000 | 17.74 / 453,968 | 74.67 / 116,704 | 11.11 / 1,071,684 |
| 6000-2000 | 2.61 / 119,928 | 1.64 / 32,924 | 0.77 / 163,052 |
| 8190-512 | 0.60 / 30,368 | 0.77 / 8,088 | 0.19 / 33,708 |
| 8216-1000 | 2.76 / 38,984 | 3.46 / 17,696 | 1.08 / 101,712 |

## Verification

All 56 inputs passed the two split checks and all 2,856 IMI files
decoded to the corresponding RGB8 raster. Both codec backends pass
seven focused library tests. Strict Clippy and the no-std lab build pass.
The report uses 434 completed timing groups, including 72 repeated
cells across the three shuffled layouts.

## Reproduce the native probe

```sh
cargo build --locked --release -p imij --features lab-zstd --example lossless_lz_study
target/release/examples/lossless_lz_study freeze INPUT_DIR INPUT_DIR 1 stage-c.json
cargo build --locked --release -p imij --features lab-zstd,lab-zenzstd --example lossless_lz_study
target/release/examples/lossless_lz_study freeze INPUT_DIR INPUT_DIR 1 stage-rust.json
```

Each input directory holds a packed RGB8 `pixels` file and a `size`
file containing width and height. Compare the printed payload identities
to establish cross-decoder input parity.

The external receipt `imi-train-zstd-2026-12-01-receipts.tar.gz` has 1,735,451
bytes and XXH3-128 `a6fa8ab754c2ef8460d55561a5db29c5`. It contains raw timings, per-image
finalist medians, exact split and source records, Linux PMU counters,
profile summaries, and the preparation and analysis scripts. All 2,856
IMI files, the input crops, and the external codec controls were
retained in the external study archive.

[Prior native LZ and Zstd study](lossless_zstd_groups_2026-12-01.md)
