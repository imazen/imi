#![cfg(feature = "cli")]

use imij_set::HashAlgorithm;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{fs, path::PathBuf, process::Command, time::SystemTime};

static NEXT_SCRATCH_ID: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let seq = NEXT_SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "archive-cli-{}-{}-{seq}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_imij-set"));
        command.current_dir(&self.0);
        command
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn pack_list_and_verify_wide_digests() {
    let scratch = Scratch::new();
    fs::write(scratch.0.join("first image.imij"), b"abc").unwrap();
    fs::write(scratch.0.join("scores.json"), b"{}").unwrap();
    let help = scratch.command().arg("--help").output().unwrap();
    assert!(help.status.success());
    assert!(
        String::from_utf8(help.stdout)
            .unwrap()
            .contains("blake3-256")
    );
    for (name, algorithm) in [
        ("xxh3-128", HashAlgorithm::Xxh3_128),
        ("blake3-256", HashAlgorithm::Blake3_256),
    ] {
        let archive = format!("{name}.imijset");
        let args = [
            "pack",
            "--hash",
            name,
            "--pack-index",
            &archive,
            "first image.imij",
            "scores.json",
        ];
        let packed = scratch.command().args(args).output().unwrap();
        assert!(
            packed.status.success(),
            "{}",
            String::from_utf8_lossy(&packed.stderr)
        );
        let listing = scratch.command().args(["list", &archive]).output().unwrap();
        assert!(listing.status.success());
        let listing = String::from_utf8(listing.stdout).unwrap();
        assert!(listing.contains(&format!(
            "0\t3\t{name}\t{:x}\t\"first image.imij\"",
            algorithm.try_digest(b"abc", None).unwrap()
        )));
        let verified = scratch
            .command()
            .args(["verify", &archive])
            .output()
            .unwrap();
        assert!(verified.status.success());
        assert_eq!(verified.stdout, b"Verified 2 entries (5 payload bytes).\n");

        let path = scratch.0.join(&archive);
        let mut contents = fs::read(&path).unwrap();
        let exists = scratch.command().args(args).output().unwrap();
        assert!(!exists.status.success());
        assert_eq!(fs::read(&path).unwrap(), contents);

        contents[0] ^= 1;
        fs::write(&path, contents).unwrap();
        let damaged = scratch
            .command()
            .args(["verify", &archive])
            .output()
            .unwrap();
        assert_eq!(damaged.status.code(), Some(1));
        assert!(damaged.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&damaged.stderr).contains("entry 0: entry checksum mismatch")
        );
    }
}

#[test]
fn upgrade_v2_cli_rewrites_retired_v2_archive_and_refuses_overwrite() {
    let scratch = Scratch::new();

    // Synthesize a minimal valid IMIJSET\x02 file on disk.
    let mut w = imij_set::Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap();
    let mut meta = imij_set::EntryMetadata::default();
    meta.set_filename(Some("sample.imi".into()));
    w.insert_with_metadata(
        1,
        5,
        0,
        imij_set::Summary::default(),
        &meta,
        &mut b"hello".as_slice(),
    )
    .unwrap();
    let (mut bytes, snap) = w.finish().unwrap();
    let at = bytes.len() - snap.footer_len() as usize;
    let v3_footer = bytes.split_off(at);
    let root_off = u64::from_le_bytes(v3_footer[16..24].try_into().unwrap());
    let root_len = u64::from_le_bytes(v3_footer[24..32].try_into().unwrap());
    let root_digest = HashAlgorithm::Blake3_256
        .try_digest(
            &bytes[root_off as usize..(root_off + root_len) as usize],
            None,
        )
        .unwrap();
    let mut v2_footer = b"IMIJSET\x02".to_vec();
    let end = (at + 136) as u64;
    for n in [end, u64::MAX, root_off, root_len] {
        v2_footer.extend_from_slice(&n.to_le_bytes());
    }
    v2_footer.extend_from_slice(root_digest.as_bytes());
    for n in [1u64, 0u64, 1u64] {
        v2_footer.extend_from_slice(&n.to_le_bytes());
    }
    v2_footer.push(HashAlgorithm::Blake3_256.wire());
    v2_footer.extend_from_slice(&[0u8; 7]);
    let fdigest = HashAlgorithm::Blake3_256
        .try_digest(&v2_footer, None)
        .unwrap();
    v2_footer.extend_from_slice(fdigest.as_bytes());
    assert_eq!(v2_footer.len(), 136);
    bytes.extend_from_slice(&v2_footer);
    fs::write(scratch.0.join("old.imijset"), &bytes).unwrap();

    // Direct list/verify on v2 MUST fail closed with upgrade-v2 guidance.
    let list_v2 = scratch
        .command()
        .args(["list", "old.imijset"])
        .output()
        .unwrap();
    assert!(!list_v2.status.success());
    assert!(
        String::from_utf8_lossy(&list_v2.stderr).contains("upgrade-v2"),
        "stderr: {}",
        String::from_utf8_lossy(&list_v2.stderr)
    );

    // upgrade-v2 rewrites to v3.
    let upgraded = scratch
        .command()
        .args(["upgrade-v2", "old.imijset", "new.imijset"])
        .output()
        .unwrap();
    assert!(
        upgraded.status.success(),
        "{}",
        String::from_utf8_lossy(&upgraded.stderr)
    );
    assert!(
        String::from_utf8_lossy(&upgraded.stdout).contains("Upgraded v2 archive to v3"),
        "stdout: {}",
        String::from_utf8_lossy(&upgraded.stdout)
    );

    // Refuses to overwrite existing output.
    let second = scratch
        .command()
        .args(["upgrade-v2", "old.imijset", "new.imijset"])
        .output()
        .unwrap();
    assert!(!second.status.success());

    // Rewritten v3 passes both verify and list!
    let verify = scratch
        .command()
        .args(["verify", "new.imijset"])
        .output()
        .unwrap();
    assert!(verify.status.success());
    assert_eq!(verify.stdout, b"Verified 1 entries (5 payload bytes).\n");

    let list = scratch
        .command()
        .args(["list", "new.imijset"])
        .output()
        .unwrap();
    assert!(list.status.success());
    assert!(
        String::from_utf8(list.stdout)
            .unwrap()
            .contains("\"sample.imi\"")
    );
}

#[test]
fn verify_all_generations_catches_corrupted_superseded_history() {
    let scratch = Scratch::new();
    let path = scratch.0.join("hist.imijset");

    // Gen 1: key 1 = "gen1-old", Gen 2: key 1 = "gen2-new" (supersedes gen 1).
    let mut w1 = imij_set::Writer::new(Vec::new())
        .with_hash_algorithm(HashAlgorithm::Blake3_256)
        .unwrap();
    w1.insert(
        1,
        8,
        0,
        imij_set::Summary::default(),
        &mut b"gen1-old".as_slice(),
    )
    .unwrap();
    let (mut bytes, s1) = w1.finish().unwrap();
    let start = bytes.len() as u64;
    let mut w2 = imij_set::Writer::append(&mut bytes, &s1, start).unwrap();
    w2.insert(
        1,
        8,
        0,
        imij_set::Summary::default(),
        &mut b"gen2-new".as_slice(),
    )
    .unwrap();
    w2.finish().unwrap();
    fs::write(&path, &bytes).unwrap();

    let ok_all = scratch
        .command()
        .args([
            "verify",
            "--all-generations",
            "--max-segments",
            "16",
            "hist.imijset",
        ])
        .output()
        .unwrap();
    assert!(
        ok_all.status.success(),
        "{}",
        String::from_utf8_lossy(&ok_all.stderr)
    );
    assert!(
        String::from_utf8_lossy(&ok_all.stdout).contains("Verified 2 generation(s)"),
        "{}",
        String::from_utf8_lossy(&ok_all.stdout)
    );

    // Corrupt byte 0 (gen 1's superseded blob). Latest-only verify passes, --all-generations catches it!
    bytes[0] ^= 0xFF;
    fs::write(&path, &bytes).unwrap();
    let latest_only = scratch
        .command()
        .args(["verify", "hist.imijset"])
        .output()
        .unwrap();
    assert!(latest_only.status.success());
    let all_fail = scratch
        .command()
        .args(["verify", "--all-generations", "hist.imijset"])
        .output()
        .unwrap();
    assert!(!all_fail.status.success());
    assert!(
        String::from_utf8_lossy(&all_fail.stderr)
            .contains("gen 1 entry 1: entry checksum mismatch"),
        "{}",
        String::from_utf8_lossy(&all_fail.stderr)
    );
}
