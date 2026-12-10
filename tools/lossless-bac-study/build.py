#!/usr/bin/env python3
"""Generate a runnable Cargo crate for the lossless B -> A -> C study."""

import argparse
import json
from pathlib import Path
import shutil
import tomllib

MINLZ_RS_GIT = "https://github.com/minio/minlz-rs.git"
MINLZ_RS_REV = "9b77da205298da13908227deef36f4a798e0b416"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_manifest", type=Path, help="Path to reference codec Cargo.toml")
    parser.add_argument("imij_dir", type=Path, help="Path to imij crate directory")
    parser.add_argument("output", type=Path, help="Output build directory under ~/tmp")
    parser.add_argument("--reference-path", type=Path, default=None)
    parser.add_argument("--minlz-path", type=Path, default=None)
    args = parser.parse_args()

    pkg = tomllib.loads(args.release_manifest.read_text())["package"]
    src_root = Path(__file__).parent / "src"
    dst_src = args.output / "src"
    args.output.mkdir(parents=True, exist_ok=True)
    if dst_src.exists():
        shutil.rmtree(dst_src)
    shutil.copytree(src_root, dst_src)

    if args.reference_path is not None:
        ref_dep = (
            f'reference_codec = {{ package = {json.dumps(pkg["name"])}, '
            f'path = {json.dumps(str(args.reference_path.resolve()))}, '
            f'features = ["forbid-unsafe"] }}'
        )
    else:
        ref_dep = (
            f'reference_codec = {{ package = {json.dumps(pkg["name"])}, '
            f'version = "={pkg["version"]}", features = ["forbid-unsafe"] }}'
        )

    if args.minlz_path is not None:
        minlz_dep = (
            f'minlz = {{ package = "minio-minlz", '
            f'path = {json.dumps(str(args.minlz_path.resolve()))}, '
            f'features = ["unstable-internals"] }}'
        )
    else:
        minlz_dep = (
            f'minlz = {{ package = "minio-minlz", git = {json.dumps(MINLZ_RS_GIT)}, '
            f'rev = {json.dumps(MINLZ_RS_REV)}, features = ["unstable-internals"] }}'
        )

    imij_dep = (
        f'imij = {{ path = {json.dumps(str(args.imij_dir.resolve()))}, '
        f'features = ["std", "encode", "lab"] }}'
    )

    (args.output / "Cargo.toml").write_text(f"""[package]
name = "lossless-bac-study"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[lib]
name = "lossless_bac_study"
path = "src/lib.rs"

[[bin]]
name = "lossless-bac-study"
path = "src/main.rs"

[dependencies]
archmage = {{ version = "=0.9.33", features = ["avx512"] }}
bytemuck = "=1.25.2"
{imij_dep}
lz4_flex = "=0.14.2"
{minlz_dep}
png = "=0.18.1"
qoi = "=0.4.1"
rayon = "=1.12.0"
{ref_dep}
serde = {{ version = "=1.0.230", features = ["derive"] }}
serde_json = "=1.0.157"
zenbench = "=0.1.12"
zenflate = "=0.6.0"
zenhash = {{ version = "=0.1.0", features = ["xxh3"] }}
zenzstd = "=0.2.0"

[profile.release]
lto = "thin"
codegen-units = 1

[patch.crates-io]
zencodec = {{ git = "https://github.com/imazen/zencodec", rev = "119f31336e3d9a32aa7d78290cfc17035b78f050" }}
zenpixels = {{ git = "https://github.com/imazen/zenpixels", rev = "3286169c7ef5b1e66ac841c3d8204eb54e390f8c" }}
how-far = {{ git = "https://github.com/imazen/how-far", rev = "571bf1a2fc92e5b99c3777f8ff81bafab7666a75" }}
""")
    print(f"Generated {args.output}")


if __name__ == "__main__":
    main()
