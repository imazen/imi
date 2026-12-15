# Shipping status

The 0.1.0 candidates cover the V4 image codec, append-only archives, and
columnar tables. The manifests have publication disabled. The
[build guide](BUILDING.md#release-verification) lists the release checks, and
[CI](../.github/workflows/ci.yml) runs on main, pull requests, manual dispatch,
and version tags. Use [implementation coverage](V4_IMPLEMENTATION.md) for
qualification evidence and the [wire choices](V4_FREEZE_WIRE_CHOICES.md) for
remaining format decisions.

| Component | Release scope |
| --- | --- |
| imij | V4 packed and planar images, sequences, regions, integrity checks, and bounded I/O |
| imij-set | Append-only archives, indexed blob and range access, governed scopes, and the archive CLI |
| imij-table | Row-group writing and projection, bounded decoding, and optional Arrow conversion |

Selected reads and hosted demonstrations cover their exercised routes. Exact
release-head test, documentation, package, and CI receipts establish the
release gate for the full candidate. The
[December 2 integration snapshot](archive/SHIPPING_STATUS_2026-12-02.md)
records earlier branch disposition, measurements, and follow-up work.
