# IMI forward XYB block traversal, 2026-11-29 UTC

The forward color kernel zips eight-sample chunks across the three planes and
loads and stores those arrays directly. It spells out the three XYB opsin sums
in their original order and uses the existing cube-root approximation.

Both binaries use IMI main at `912a5e72afdf`, with the block traversal change
applied to the candidate. Built with rustc 1.100.0 and the locked release profile.
Measured on a Ryzen 9 9950X3D (Zen 5), pinned to logical CPU 8, one codec thread.
The harness calls `ImiEncoderConfig::lossy(85.0).encode_samples` with XYB and
the specified entropy coder. The roundtrip also calls `imij::decode_into` into
a reused RGB8 buffer.

Two 1024×1024 packed RGB8 inputs, with XXH3-128 hashes.

- Photo crop decoded from the zenjpeg XYB 4:4:4 sequential witness (
  `4df77d51a725d6bf3cb961e14f4681ed`).
- Synthetic UI with flat panels, lines, and antialiased text (
  `e1f65199af280430ad6cda9bbb9a5c0d`).

Each cell uses four paired processes in alternating order, 100 iterations per
process. Throughput uses median `perf stat` task-clock. Paired gain is the
median of the per-pair throughput ratios. Peak RSS from `run-heavy` was
0.02 GiB for encode and 0.03 GiB for roundtrip.

| Input | Entropy | Operation | Main MPx/s | Candidate MPx/s | Paired gain | Pair range |
|---|---|---|---:|---:|---:|---:|
| Photo | Run-level | Encode | 107.25 | 107.52 | +0.30% | −0.34% to +1.26% |
| Photo | Run-level | Roundtrip | 82.21 | 82.75 | +0.70% | +0.30% to +0.93% |
| Photo | Split-Huffman | Encode | 140.37 | 141.86 | +1.09% | +0.56% to +1.35% |
| Photo | Split-Huffman | Roundtrip | 114.29 | 115.66 | +1.25% | +1.19% to +1.56% |
| Screen | Run-level | Encode | 141.88 | 142.33 | +0.43% | −0.94% to +2.41% |
| Screen | Run-level | Roundtrip | 120.02 | 121.28 | +1.13% | +0.24% to +1.50% |
| Screen | Split-Huffman | Encode | 157.51 | 158.56 | +0.55% | +0.28% to +0.96% |
| Screen | Split-Huffman | Roundtrip | 133.06 | 135.02 | +1.33% | +1.05% to +1.84% |

All four encoded files and all four decoded buffers matched their main
counterparts byte for byte. File sizes, in table order by input and coder,
were 67,047, 85,928, 31,997, and 49,057 bytes. Median retired instruction
counts changed by −0.001% to +0.008%. The clock gains are small and reflect
two inputs and one link layout per build on one CPU.
