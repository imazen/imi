# Floating-point error bounds

[Format guide](../../SPEC.md)

### 1.4 Reconstructed floating-point guarantees

Optional outer header record 6 declares excluded IEEE classes for each
channel of the reconstructed image. It is even and can be skipped by readers
that do not use it. Its scope is the stored channels of this header's image.
Previews, later sequence items, and nested plane tiles have their own headers.
The declaration has no effect on entropy or sample reconstruction.

```
version     u8                 1
excluded    u8 × count         packed: channel_count (stored channel order);
                               planar: plane_count (plane order)
```

In version 1, bit 0 excludes all NaNs, bit 1 excludes both infinities, and
bit 2 excludes both signs of subnormal. Bits 3–7 are reserved and must be zero
(`Corrupt`). A zero mask makes no claim for that channel/plane.
- **Packed images:** valid only for `F16`, `F32`, and `F64`; `excluded` length
  must equal `channel_count`; an all-zero list is `Corrupt` (omit the record
  instead).
- **Planar images (`HEADER_PLANAR`):** `excluded` length must equal
  `plane_count`; every mask byte is validated (`mask & !7 == 0`, and any
  integer plane MUST have `mask == 0`, else `Corrupt`), while an all-zero list
  is accepted by the planar parser. Strict planar verifiers should retain and
  check every declared plane's mask (including plane index `>= 4`).

A recognized version with wrong length, reserved bit, or nonzero mask on a
non-floating sample type is `Corrupt`. Readers skip unknown versions without
using any guarantee. An empty record is `Corrupt`.

Verification classifies the original exponent and fraction bits at the
stored width. It occurs before widening, calibration, or conversion.
Both signed zeros are allowed. The guarantee applies to reconstructed
samples, irrespective of the encoder's source, and excludes row padding.
Exact writers can verify the source directly. A forward writer can write
the declaration in its opening header and check each group before
publishing the group's bytes. A producer must finish successfully for the
declaration to cover a complete image.

A reader can inspect the bounded header before requesting pixels. Strict
validation checks every reconstructed sample covered by a recognized
guarantee. A checked crop or group establishes the guarantee for the samples
it checks. A declaration from an untrusted producer requires sample
verification before it can drive a specialized kernel. File checksums
check the declared bytes and do not authenticate the producer or establish
sample-class guarantees. The ordinary decoding contract returns the
stored samples. Calibration ranges and missing-value rules in
[SPEC 1.5](science.md#15-science-records-calb-axes-cord-smdt-catg) are separate.
