# Zstd inside native IMI V4 lossless groups

## Codec and inputs

Source `eda731c6` writes complete RGB8 V4 IMI files, including the ordinary
numeric group directory. The `lab-zstd` feature opts into the experimental
group grammar. Each group stores one Zstd frame over separated token and
residual streams. Linear and 2D use IMI's own pixel match finder. 2D uses
the same 72 nearby offset codes as the previous Huffman and rANS study.
Extra distance and length bits stay in their native bitstream. The encoder
uses the same two native match schedules and palette search and picks
using complete group byte counts. The raw-plane and subtract-green
controls write literals and decode the planes straight into RGB8. The
predicted control applies per-cell prediction to literals.

The control is ordinary IMI effort 7.5. The previous full native 2D
Huffman and rANS files are reused byte for byte. The new candidates use
libzstd 1.6.0 at levels 1 and 15. Both native IMI executables decode
the same bytes through the public, strided `decode_into_threads`
entry point. The Rust build uses zenzstd `21ba0c2` with SIMD. The
sixteen frozen witnesses are one screen, map, photo, and indexed
RGB raster each at 512 × 512, 1,000 × 1,000, 2,000 × 2,000 and
4,000 × 3,000. Lab groups target 256 KiB of uncompressed whole rows.
WebP and crop PNG are the retained complete controls.
[Native Huffman and rANS permutation study](lossless_lz_permutations_2026-11-30.md) ·
[Optimized PNG and JPEG XL e13 controls](jxl_modular_e13_2026-11-30.md)

Each timing cell requires 24 interleaved zenbench rounds with duplicate
ordinary-IMI A/A arms. Whole compressed files and the output buffer are
resident. The two same-file decoder runs each pin 1, 2, 4 and 8 workers
to physical cores on a Ryzen 9 7900X. Resource thresholds are disabled,
so these are exploratory medians. Both releases verify every timed
input against the original raster at each worker count before measuring.
A separately encoded 12 MP screen file set reproduces all ten native
C-build outputs byte for byte when encoded using the Rust decoder build
with four encoder workers. The libzstd encoder is common to both builds.

## Size and decode trade-offs

Full native 2D reduced bytes in all 32 matched Zstd distance comparisons.
Against linear at level 15, the summed savings across the four images at
each size were 0.61%, 1.21%, 1.88% and 1.97%. The biggest individual
reduction was 14.69% on the 12 MP indexed image. At one worker the
summed libzstd decode time changed by +0.1% to +0.4% across the four
sizes. Decode times differed much more against ordinary IMI.

The smallest Zstd file was smaller than ordinary IMI on the three
smaller screenshots and the 512 × 512 indexed image. The small screen
winners decoded faster with libzstd at each observed worker count.
The earlier native Huffman choices were smaller on all three screens.
The smallest Zstd photo, map and indexed candidate at 12 MP was
9.15%, 9.72% and 66.39% larger than ordinary IMI, respectively.

On the 12 MP screenshot, 2D plus level-15 Zstd without the color
cache was 3.46% larger than ordinary IMI and took 2.42× and 2.10× as
long at one and eight workers with libzstd. It was 6.55% larger than
full native rANS and took 19% less time at one worker in the same run.
The 12 MP screenshot direct-plane level-1 file decoded in 12.315 /
2.804 ms at one / eight workers with libzstd and was 2.11× ordinary
IMI's size.

The smallest Zstd files were larger than matched WebP in all 16 cases
and smaller than the crop PNG in all 16. The 12 MP screen Zstd winner
was 14.95% larger than WebP, 22.36% smaller than optimized PNG and
32.84% larger than effort-13 JPEG XL Modular.

All 64 timing groups per backend are complete. The duplicate ordinary
control ranges were -11.94% to +8.53% with libzstd and -8.25% to +20.04% with
zenzstd. Peak RSS was 0.29 GiB and 0.30 GiB for the
respective timing jobs. The two executables ran in consecutive sessions.
Ordinary-IMI drift contextualizes differences between sessions and binaries.

| Workers | Median zenzstd / libzstd time, 160 identical Zstd files | Ordinary IMI time drift across binaries |
| ---: | ---: | ---: |
| 1 | 1.231× | -2.5% to +0.7% |
| 2 | 1.226× | -1.6% to +1.7% |
| 4 | 1.202× | -15.8% to +21.5% |
| 8 | 1.197× | -16.5% to +27.9% |

## Native linear versus 2D distances

Both candidates enable the same color transforms, color cache, palette,
prediction and spatial models at the same Zstd level. Each aggregate row sums
complete file bytes and the median decode times of the four matched
images. Each median comes from 24 rounds on the Ryzen 9 7900X.

### libzstd decode

| Raster | Zstd level | Bytes, linear → 2D | Byte change | 1t ms, linear → 2D | 2t ms, linear → 2D | 4t ms, linear → 2D | 8t ms, linear → 2D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 1 | 578,265 → 573,701 | -0.79% | 9.034 → 9.046 | 6.229 → 6.231 | 3.545 → 3.541 | 3.583 → 3.562 |
| 512 × 512 | 15 | 563,272 → 559,831 | -0.61% | 9.030 → 9.041 | 6.232 → 6.235 | 3.534 → 3.549 | 3.561 → 3.576 |
| 1 MP | 1 | 2,119,403 → 2,092,021 | -1.29% | 32.917 → 33.067 | 17.942 → 17.992 | 10.755 → 9.965 | 8.211 → 8.116 |
| 1 MP | 15 | 2,023,048 → 1,998,504 | -1.21% | 32.867 → 32.905 | 17.876 → 17.895 | 10.473 → 11.817 | 8.039 → 8.040 |
| 4 MP | 1 | 7,327,257 → 7,171,922 | -2.12% | 114.077 → 114.650 | 59.859 → 60.101 | 37.664 → 36.339 | 18.551 → 18.480 |
| 4 MP | 15 | 6,880,984 → 6,751,840 | -1.88% | 113.795 → 114.153 | 59.721 → 59.872 | 35.548 → 36.404 | 18.375 → 18.461 |
| 12 MP | 1 | 23,281,906 → 22,771,966 | -2.19% | 364.080 → 365.727 | 190.375 → 191.103 | 114.425 → 116.371 | 60.888 → 61.993 |
| 12 MP | 15 | 21,823,608 → 21,392,784 | -1.97% | 363.118 → 364.509 | 190.207 → 190.391 | 112.197 → 114.161 | 60.537 → 59.859 |

### zenzstd decode

| Raster | Zstd level | Bytes, linear → 2D | Byte change | 1t ms, linear → 2D | 2t ms, linear → 2D | 4t ms, linear → 2D | 8t ms, linear → 2D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 1 | 578,265 → 573,701 | -0.79% | 11.124 → 11.146 | 7.623 → 7.641 | 4.327 → 4.351 | 4.303 → 4.317 |
| 512 × 512 | 15 | 563,272 → 559,831 | -0.61% | 10.972 → 10.964 | 7.519 → 7.525 | 4.284 → 4.285 | 4.252 → 4.257 |
| 1 MP | 1 | 2,119,403 → 2,092,021 | -1.29% | 40.419 → 40.536 | 21.960 → 22.069 | 11.899 → 12.354 | 9.192 → 9.214 |
| 1 MP | 15 | 2,023,048 → 1,998,504 | -1.21% | 40.056 → 40.082 | 21.731 → 21.770 | 11.908 → 11.368 | 9.172 → 9.201 |
| 4 MP | 1 | 7,327,257 → 7,171,922 | -2.12% | 139.858 → 140.362 | 73.217 → 73.610 | 43.191 → 43.742 | 24.179 → 23.249 |
| 4 MP | 15 | 6,880,984 → 6,751,840 | -1.88% | 139.685 → 139.836 | 73.257 → 73.314 | 43.095 → 43.032 | 22.403 → 24.082 |
| 12 MP | 1 | 23,281,906 → 22,771,966 | -2.19% | 445.694 → 447.759 | 232.739 → 233.806 | 139.459 → 138.125 | 69.531 → 69.857 |
| 12 MP | 15 | 21,823,608 → 21,392,784 | -1.97% | 449.092 → 449.562 | 234.627 → 235.060 | 139.770 → 141.290 | 69.155 → 70.579 |

### All 32 matched file pairs

Decode percentages use libzstd and compare the 2D median to the
linear median. Positive percentages mean longer decode times.

| Raster | Content | Zstd level | Linear bytes | 2D bytes | Byte change | 1t decode change | 2t decode change | 4t decode change | 8t decode change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | screen | 1 | 5,908 | 5,699 | -3.54% | -0.6% | -0.8% | +0.8% | +1.4% |
| 512 × 512 | screen | 15 | 5,709 | 5,497 | -3.71% | +0.8% | -0.8% | +1.1% | -3.9% |
| 512 × 512 | map | 1 | 220,125 | 217,573 | -1.16% | +0.2% | -0.2% | -1.0% | -0.7% |
| 512 × 512 | map | 15 | 211,291 | 209,538 | -0.83% | +0.1% | -0.1% | +0.1% | +0.0% |
| 512 × 512 | photo | 1 | 348,564 | 347,088 | -0.42% | +0.2% | +0.2% | +0.5% | -0.2% |
| 512 × 512 | photo | 15 | 342,788 | 341,625 | -0.34% | +0.2% | +0.2% | +0.7% | +0.6% |
| 512 × 512 | indexed | 1 | 3,668 | 3,341 | -8.91% | -1.3% | +0.7% | -2.7% | -5.5% |
| 512 × 512 | indexed | 15 | 3,484 | 3,171 | -8.98% | -1.2% | -0.8% | -1.7% | +6.1% |
| 1 MP | screen | 1 | 22,282 | 21,339 | -4.23% | +0.9% | +0.8% | -0.4% | -2.3% |
| 1 MP | screen | 15 | 21,523 | 20,542 | -4.56% | +1.1% | +0.7% | +4.7% | +0.8% |
| 1 MP | map | 1 | 910,599 | 899,281 | -1.24% | +0.1% | +0.0% | +10.3% | +0.5% |
| 1 MP | map | 15 | 869,474 | 860,841 | -0.99% | -0.3% | -0.4% | +1.8% | -0.3% |
| 1 MP | photo | 1 | 1,172,468 | 1,159,042 | -1.15% | +0.6% | +0.4% | -16.6% | -2.0% |
| 1 MP | photo | 15 | 1,118,464 | 1,105,213 | -1.18% | +0.3% | +0.4% | +22.6% | +0.0% |
| 1 MP | indexed | 1 | 14,054 | 12,359 | -12.06% | +1.2% | -0.7% | -3.5% | +2.4% |
| 1 MP | indexed | 15 | 13,587 | 11,908 | -12.36% | -0.2% | -0.7% | -0.3% | +0.5% |
| 4 MP | screen | 1 | 155,484 | 145,326 | -6.53% | +0.6% | +0.7% | +0.7% | +2.0% |
| 4 MP | screen | 15 | 150,263 | 140,316 | -6.62% | -0.1% | -0.7% | -1.4% | +0.3% |
| 4 MP | map | 1 | 3,551,639 | 3,504,478 | -1.33% | +0.1% | -0.1% | -4.4% | -0.7% |
| 4 MP | map | 15 | 3,397,488 | 3,361,125 | -1.07% | +0.1% | +0.0% | +0.9% | -1.2% |
| 4 MP | photo | 1 | 3,563,636 | 3,472,904 | -2.55% | +0.7% | +0.7% | -3.3% | -0.5% |
| 4 MP | photo | 15 | 3,279,172 | 3,203,590 | -2.30% | +0.5% | +0.5% | +4.4% | +1.2% |
| 4 MP | indexed | 1 | 56,498 | 49,214 | -12.89% | +0.9% | +1.3% | -1.2% | +0.4% |
| 4 MP | indexed | 15 | 54,061 | 46,809 | -13.41% | +0.3% | +0.5% | -5.3% | +6.4% |
| 12 MP | screen | 1 | 2,764,502 | 2,714,350 | -1.81% | +0.3% | +0.5% | +1.2% | -1.6% |
| 12 MP | screen | 15 | 2,586,683 | 2,544,815 | -1.62% | +0.2% | -0.6% | +7.2% | -7.8% |
| 12 MP | map | 1 | 9,438,586 | 9,301,081 | -1.46% | +0.2% | +0.1% | +1.0% | +2.6% |
| 12 MP | map | 15 | 9,011,275 | 8,904,365 | -1.19% | +0.2% | +0.2% | +0.2% | +0.8% |
| 12 MP | photo | 1 | 10,903,609 | 10,605,736 | -2.73% | +0.7% | +0.6% | +2.5% | +3.2% |
| 12 MP | photo | 15 | 10,060,087 | 9,802,357 | -2.56% | +0.6% | +0.2% | +1.3% | +0.6% |
| 12 MP | indexed | 1 | 175,209 | 150,799 | -13.93% | +0.1% | -0.4% | -1.3% | -0.8% |
| 12 MP | indexed | 15 | 165,563 | 141,247 | -14.69% | +0.4% | +0.2% | +1.2% | -0.4% |

## Smallest Zstd file by source

| Raster | Content | Ordinary IMI | Earlier native LZ min | Best IMI+Zstd | Bytes | WebP | Crop PNG | C decode ms at 1 / 2 / 4 / 8 workers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 × 512 | screen | 5,611 | 4,472 | zstd-2d-cross-l15 | 5,430 | 3,150 | 10,643 | 0.257 / 0.185 / 0.159 / 0.165 |
| 512 × 512 | map | 193,219 | 204,304 | zstd-2d-no-cache-l15 | 208,731 | 188,612 | 241,455 | 2.894 / 2.058 / 1.261 / 1.280 |
| 512 × 512 | photo | 289,832 | 314,770 | zstd-pred-l15 | 314,734 | 299,096 | 453,140 | 5.131 / 3.451 / 1.811 / 1.809 |
| 512 × 512 | indexed | 2,978 | 3,026 | zstd-pred-l15 | 2,296 | 936 | 4,354 | 2.296 / 1.511 / 0.853 / 0.862 |
| 1 MP | screen | 20,530 | 17,032 | zstd-2d-cross-l15 | 20,121 | 10,696 | 37,869 | 0.895 / 0.538 / 0.367 / 0.342 |
| 1 MP | map | 791,025 | 838,799 | zstd-2d-no-cache-l15 | 858,548 | 788,500 | 1,032,637 | 11.820 / 6.339 / 3.478 / 2.259 |
| 1 MP | photo | 944,821 | 1,012,756 | zstd-pred-l15 | 1,023,893 | 975,330 | 1,452,277 | 19.022 / 10.214 / 5.525 / 5.126 |
| 1 MP | indexed | 8,417 | 12,052 | zstd-pred-l15 | 8,798 | 2,586 | 13,853 | 8.648 / 4.475 / 2.634 / 1.640 |
| 4 MP | screen | 171,162 | 123,680 | zstd-2d-l15 | 140,316 | 78,558 | 239,720 | 4.831 / 2.714 / 1.682 / 0.977 |
| 4 MP | map | 3,077,741 | 3,286,284 | zstd-2d-no-cache-l15 | 3,346,983 | 3,131,274 | 3,966,900 | 45.352 / 23.450 / 14.235 / 7.192 |
| 4 MP | photo | 2,699,351 | 2,936,204 | zstd-pred-l15 | 2,977,436 | 2,739,084 | 3,995,234 | 70.250 / 36.109 / 21.519 / 10.363 |
| 4 MP | indexed | 25,157 | 45,823 | zstd-pred-l15 | 34,322 | 7,742 | 45,552 | 34.323 / 17.104 / 10.359 / 7.366 |
| 12 MP | screen | 2,447,455 | 2,376,521 | zstd-2d-no-cache-l15 | 2,532,069 | 2,202,820 | 3,502,989 | 51.347 / 27.524 / 16.517 / 11.430 |
| 12 MP | map | 8,069,571 | 8,718,859 | zstd-2d-no-cache-l15 | 8,853,871 | 8,383,860 | 10,420,811 | 122.012 / 63.166 / 39.168 / 19.550 |
| 12 MP | photo | 8,359,610 | 9,001,043 | zstd-pred-l15 | 9,124,403 | 8,554,580 | 12,133,386 | 207.148 / 106.284 / 64.355 / 31.477 |
| 12 MP | indexed | 62,641 | 140,976 | zstd-pred-l15 | 104,226 | 21,064 | 121,343 | 103.108 / 51.351 / 28.014 / 13.978 |

## All variants at 12 MP

### Screen

| Candidate | Bytes | libzstd 1 / 2 / 4 / 8t (ms) | zenzstd 1 / 2 / 4 / 8t (ms) |
| --- | --- | --- | --- |
| imi | 2,447,455 | 21.190 / 13.420 / 7.954 / 5.446 | 21.257 / 13.204 / 7.997 / 4.716 |
| huff-full | 2,545,136 | 59.503 / 31.941 / 19.144 / 10.729 | 59.437 / 31.619 / 19.924 / 10.164 |
| ans-full | 2,376,521 | 63.345 / 33.928 / 20.752 / 14.280 | 63.303 / 33.700 / 20.994 / 10.482 |
| zstd-planes-l1 | 5,152,056 | 12.315 / 6.651 / 4.176 / 2.804 | 25.608 / 13.437 / 8.346 / 4.856 |
| zstd-planes-l15 | 4,450,204 | 14.381 / 7.788 / 4.762 / 3.586 | 29.734 / 15.784 / 9.938 / 5.192 |
| zstd-green-l1 | 4,596,303 | 12.944 / 6.842 / 4.171 / 3.417 | 25.558 / 13.371 / 8.436 / 4.417 |
| zstd-pred-l15 | 2,687,384 | 155.224 / 80.197 / 48.077 / 28.345 | 167.083 / 87.380 / 52.254 / 27.230 |
| zstd-linear-l1 | 2,764,502 | 53.296 / 28.602 / 17.315 / 13.519 | 63.407 / 33.815 / 20.237 / 10.475 |
| zstd-linear-l15 | 2,586,683 | 53.289 / 28.812 / 16.415 / 12.637 | 64.984 / 34.783 / 21.319 / 10.842 |
| zstd-2d-l1 | 2,714,350 | 53.459 / 28.746 / 17.524 / 13.309 | 63.652 / 33.951 / 20.565 / 11.575 |
| zstd-2d-l15 | 2,544,815 | 53.378 / 28.644 / 17.603 / 11.650 | 64.960 / 34.812 / 20.561 / 11.769 |
| zstd-2d-no-cache-l15 | 2,532,069 | 51.347 / 27.524 / 16.517 / 11.430 | 62.584 / 33.572 / 20.478 / 10.393 |
| zstd-2d-cross-l15 | 3,452,845 | 36.072 / 19.430 / 12.304 / 8.699 | 48.410 / 25.998 / 16.066 / 8.855 |

### Map

| Candidate | Bytes | libzstd 1 / 2 / 4 / 8t (ms) | zenzstd 1 / 2 / 4 / 8t (ms) |
| --- | --- | --- | --- |
| imi | 8,069,571 | 33.547 / 17.924 / 10.524 / 5.127 | 33.293 / 17.691 / 11.496 / 5.105 |
| huff-full | 9,068,458 | 138.577 / 71.961 / 43.544 / 21.462 | 137.725 / 72.193 / 44.071 / 21.804 |
| ans-full | 8,735,221 | 158.373 / 82.155 / 49.438 / 24.334 | 158.158 / 82.490 / 49.143 / 23.931 |
| zstd-planes-l1 | 14,033,033 | 21.135 / 11.199 / 7.542 / 3.860 | 54.661 / 28.473 / 18.568 / 8.433 |
| zstd-planes-l15 | 13,280,473 | 23.381 / 12.357 / 8.481 / 4.356 | 58.348 / 30.493 / 19.563 / 9.245 |
| zstd-green-l1 | 12,843,873 | 21.462 / 11.228 / 7.248 / 3.848 | 54.164 / 28.013 / 17.848 / 8.791 |
| zstd-pred-l15 | 9,064,988 | 190.122 / 97.029 / 57.726 / 27.749 | 222.888 / 114.681 / 67.898 / 32.434 |
| zstd-linear-l1 | 9,438,586 | 123.927 / 64.684 / 39.766 / 19.181 | 154.818 / 80.781 / 47.898 / 23.902 |
| zstd-linear-l15 | 9,011,275 | 123.670 / 64.389 / 39.146 / 19.779 | 155.567 / 81.237 / 49.314 / 23.651 |
| zstd-2d-l1 | 9,301,081 | 124.148 / 64.722 / 40.164 / 19.680 | 155.005 / 80.883 / 48.541 / 23.412 |
| zstd-2d-l15 | 8,904,365 | 123.886 / 64.530 / 39.214 / 19.933 | 155.322 / 81.292 / 49.820 / 23.920 |
| zstd-2d-no-cache-l15 | 8,853,871 | 122.012 / 63.166 / 39.168 / 19.550 | 152.588 / 80.832 / 49.036 / 23.351 |
| zstd-2d-cross-l15 | 11,395,798 | 79.716 / 41.656 / 26.243 / 12.361 | 116.843 / 61.125 / 37.608 / 18.224 |

### Photo

| Candidate | Bytes | libzstd 1 / 2 / 4 / 8t (ms) | zenzstd 1 / 2 / 4 / 8t (ms) |
| --- | --- | --- | --- |
| imi | 8,359,610 | 30.769 / 16.267 / 9.792 / 4.730 | 30.474 / 16.200 / 10.064 / 4.833 |
| huff-full | 9,656,242 | 197.197 / 102.161 / 60.207 / 29.718 | 196.552 / 101.847 / 59.723 / 30.160 |
| ans-full | 9,086,084 | 212.118 / 108.385 / 65.181 / 31.327 | 209.347 / 108.037 / 64.072 / 31.399 |
| zstd-planes-l1 | 22,933,549 | 28.131 / 14.977 / 9.809 / 4.910 | 79.897 / 41.956 / 27.001 / 12.509 |
| zstd-planes-l15 | 17,512,619 | 37.241 / 19.374 / 12.536 / 6.088 | 85.526 / 44.705 / 28.189 / 13.072 |
| zstd-green-l1 | 17,287,463 | 26.675 / 13.981 / 9.325 / 4.730 | 70.215 / 36.571 / 22.518 / 11.024 |
| zstd-pred-l15 | 9,124,403 | 207.148 / 106.284 / 64.355 / 31.477 | 252.520 / 129.901 / 74.687 / 36.871 |
| zstd-linear-l1 | 10,903,609 | 176.993 / 91.656 / 54.412 / 26.107 | 217.024 / 112.462 / 68.221 / 32.521 |
| zstd-linear-l15 | 10,060,087 | 176.235 / 91.557 / 53.663 / 26.023 | 218.153 / 112.908 / 65.963 / 32.299 |
| zstd-2d-l1 | 10,605,736 | 178.247 / 92.226 / 55.788 / 26.940 | 218.654 / 113.302 / 65.915 / 32.413 |
| zstd-2d-l15 | 9,802,357 | 177.285 / 91.760 / 54.337 / 26.187 | 218.871 / 113.244 / 67.721 / 32.419 |
| zstd-2d-no-cache-l15 | 9,673,954 | 175.558 / 90.404 / 54.267 / 25.554 | 215.735 / 112.006 / 67.396 / 32.313 |
| zstd-2d-cross-l15 | 13,665,345 | 114.981 / 59.447 / 35.693 / 17.362 | 158.452 / 81.771 / 48.275 / 24.041 |

### Indexed

| Candidate | Bytes | libzstd 1 / 2 / 4 / 8t (ms) | zenzstd 1 / 2 / 4 / 8t (ms) |
| --- | --- | --- | --- |
| imi | 62,641 | 9.366 / 5.029 / 3.292 / 2.094 | 9.394 / 5.027 / 2.993 / 2.571 |
| huff-full | 169,105 | 10.698 / 5.822 / 3.169 / 2.193 | 10.720 / 5.760 / 3.148 / 2.373 |
| ans-full | 167,842 | 10.894 / 5.900 / 3.229 / 2.237 | 11.004 / 5.922 / 3.220 / 2.580 |
| zstd-planes-l1 | 401,015 | 8.719 / 4.564 / 2.497 / 1.726 | 11.424 / 5.858 / 3.302 / 2.428 |
| zstd-planes-l15 | 230,856 | 8.034 / 4.128 / 2.288 / 1.621 | 9.971 / 5.150 / 2.835 / 2.229 |
| zstd-green-l1 | 399,656 | 8.909 / 4.513 / 2.486 / 1.778 | 11.537 / 5.947 / 3.479 / 2.669 |
| zstd-pred-l15 | 104,226 | 103.108 / 51.351 / 28.014 / 13.978 | 101.760 / 51.919 / 28.306 / 17.826 |
| zstd-linear-l1 | 175,209 | 9.863 / 5.432 / 2.933 / 2.081 | 10.445 / 5.681 / 3.103 / 2.633 |
| zstd-linear-l15 | 165,563 | 9.924 / 5.448 / 2.972 / 2.098 | 10.388 / 5.699 / 3.174 / 2.364 |
| zstd-2d-l1 | 150,799 | 9.872 / 5.408 / 2.896 / 2.065 | 10.448 / 5.670 / 3.105 / 2.456 |
| zstd-2d-l15 | 141,247 | 9.961 / 5.457 / 3.007 / 2.089 | 10.408 / 5.712 / 3.188 / 2.472 |
| zstd-2d-no-cache-l15 | 141,270 | 7.419 / 4.146 / 2.241 / 1.744 | 7.831 / 4.358 / 2.403 / 2.203 |
| zstd-2d-cross-l15 | 111,164 | 9.846 / 5.398 / 2.911 / 1.807 | 10.118 / 5.557 / 3.087 / 2.268 |

## Verification and Wasm size

The two backends each pass six focused tests. They cover the full
384-case Zstd option and content cross-product, strided output, maximum
group geometry, malformed frame extents, and the ordinary whole-image
and region readers. Strict Clippy passes for the native lab library
and benchmark. The pure Rust decoder builds with no default features.
The locked browser binding also builds.

A stripped, thin-LTO SIMD128 WASI pixel-check executable decoded all
160 new files exactly in Wasmtime 40.0.1. The control build decoded a
retained ordinary file and refused the experimental file's head. WASI
size here measures the complete test executable with otherwise identical
features, with `lab-zenzstd` enabled on the integrated build.

| WASI executable | Raw bytes | Gzip 9 | Brotli 11 |
| --- | ---: | ---: | ---: |
| Control | 1,918,414 | 651,622 | 482,437 |
| Integrated zenzstd | 1,974,228 | 671,760 | 499,089 |
| Added bytes | 55,814 | 20,138 | 16,652 |

The separate Atlas WASI CLI reports an existing exhaustive-match error
in its color conversion. The same check on frozen source `c007d33`
reports the same error. Native ARM and browser timing are unmeasured.
The [dictionary and ICC study](zenzstd_webp_dictionaries_2026-11-30.md)
used separate compression trials. This study's group frames are
self-contained.

## Reproduction

The benchmark expects packed RGB8 in `INPUT_DIR/pixels` and width and
height in `INPUT_DIR/size`. Put the retained ordinary `imi`,
`huff-full` and `ans-full` controls alongside the new candidates in
`FILES_DIR` before measuring them together.

```sh
cargo build --locked --release -p imij --features lab-zstd --example lossless_lz_study
target/release/examples/lossless_lz_study prepare-zstd INPUT_DIR FILES_DIR 1
target/release/examples/lossless_lz_study measure INPUT_DIR FILES_DIR 4 timing-c.json zstd-linear-l15 zstd-2d-l15 huff-full ans-full

cargo build --locked --release -p imij --features lab-zstd,lab-zenzstd --example lossless_lz_study
target/release/examples/lossless_lz_study measure INPUT_DIR FILES_DIR 4 timing-rust.json zstd-linear-l15 zstd-2d-l15 huff-full ans-full
```

The external receipt `imi-native-zstd-2026-12-01-receipts.tar.gz` has 960,942
bytes and XXH3-128 `99593bd29bf8c4adc682685484143671`. It retains every raw timing
group and per-arm median, both binary identities, all preparation
manifests, the input and file identities, the Wasm receipts, and the
commands used to reproduce the measurements. The 208 candidate and
control files and the 16 source PNGs are retained with the study.
