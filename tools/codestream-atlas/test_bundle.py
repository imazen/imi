#!/usr/bin/env python3
"""Atlas bundles retain both wire specifications, source links, and grouped lazy-trace mode."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BUNDLE = Path(__file__).with_name("bundle.py")


class BundleTests(unittest.TestCase):
    def setUp(self):
        scratch = Path.home() / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(prefix="imi-v4-atlas-", dir=scratch)
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name)
        self.traces = self.base / "traces"
        self.traces.mkdir()
        (self.traces / "fixture--v4.json").write_text(json.dumps({
            "schema": "zen-codestream-trace/0", "codec": "imi",
            "file": {"bytes": 1024, "base64": "AAAA"},
            "image": {"width": 32, "height": 32, "channels": "RGB", "sample": "U8"},
            "decode": "ok",
            "checks": {"problems": [], "unattributed": []},
            "nodes": [{"id": 0, "parent": None, "spec": "V4:6.1", "label": "XXH3-128 object digest"}],
        }))

    def run_bundle(self, spec, output, extra=()):
        return subprocess.run([sys.executable, str(BUNDLE), str(self.traces),
                               str(spec), str(output), *extra], text=True, capture_output=True)

    def test_both_specs_and_links_survive_bundling(self):
        output = self.base / "data.js"
        result = self.run_bundle(ROOT / "SPEC.md", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        text = output.read_text()
        self.assertTrue(text.startswith("window.ATLAS="))
        atlas = json.loads(text[len("window.ATLAS="):].strip().removesuffix(";"))
        for section in ["1.0", "V4:3", "V4:4", "V4:5.1", "V4:6.1"]:
            self.assertTrue(atlas["spec"][section]["text"], section)
        self.assertIn("[rank/select implementation](imij/src/v4/layout.rs)",
                      atlas["spec"]["V4:5.1"]["text"])
        self.assertEqual(atlas["files"][0]["nodes"][0]["spec"], "V4:6.1")

    def test_split_traces_grouped_bundle_is_lightweight(self):
        output = self.base / "data-split.js"
        split_dir = self.base / "out-traces"
        groups_json = self.base / "groups.json"
        groups_json.write_text(json.dumps({
            "groups": [{"id": "fixture", "title": "Test Fixture", "category": "Photo", "blurb": "Sample"}],
            "presets": {
                "fixture--v4": {
                    "groupId": "fixture", "presetId": "v4", "presetLabel": "V4 Compact",
                    "track": "lossless", "tech": "rANS + Zstd", "name": "Test Fixture · V4 Compact",
                }
            }
        }))
        result = self.run_bundle(ROOT / "SPEC.md", output,
                                 extra=("--split-traces", str(split_dir), "--groups", str(groups_json)))
        self.assertEqual(result.returncode, 0, result.stderr)
        atlas = json.loads(output.read_text()[len("window.ATLAS="):].strip().removesuffix(";"))
        self.assertEqual(atlas["format"], "v4-grouped/1")
        self.assertEqual(len(atlas["groups"]), 1)
        self.assertNotIn("nodes", atlas["files"][0])
        self.assertEqual(atlas["files"][0]["traceUrl"], "traces/fixture--v4.json")
        self.assertTrue((split_dir / "fixture--v4.json").is_file())
        full = json.loads((split_dir / "fixture--v4.json").read_text())
        self.assertEqual(full["nodes"][0]["spec"], "V4:6.1")
        self.assertLess(output.stat().st_size, 25 * 1024 * 1024)

    def test_missing_v4_spec_fails_before_output(self):
        spec = self.base / "SPEC.md"
        shutil.copyfile(ROOT / "SPEC.md", spec)
        output = self.base / "missing.js"
        result = self.run_bundle(spec, output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SPEC_V1.md", result.stderr)
        self.assertFalse(output.exists())

    def test_viewer_scripts_parse(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node is required for the Atlas source check")
        html = BUNDLE.with_name("index.html").read_text()
        class InlineScriptCollector(HTMLParser):
            def __init__(self):
                super().__init__()
                self._in_script = False
                self._buf = []
                self.inline = []

            def handle_starttag(self, tag, attrs):
                if tag.lower() == "script" and not dict(attrs).get("src"):
                    self._in_script = True
                    self._buf = []

            def handle_data(self, data):
                if self._in_script:
                    self._buf.append(data)

            def handle_endtag(self, tag):
                if tag.lower() == "script" and self._in_script:
                    body = "".join(self._buf)
                    if body.strip():
                        self.inline.append(body)
                    self._in_script = False
                    self._buf = []

        collector = InlineScriptCollector()
        collector.feed(html)
        inline = collector.inline
        self.assertTrue(inline, "viewer has no inline program")
        for source in ["v4-grid.js", "wasi-worker.js"]:
            self.assertIn(f'src="{source}"' if source == "v4-grid.js" else source, html)
            result = subprocess.run([node, "--check", str(BUNDLE.with_name(source))],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        for i, script in enumerate(inline):
            path = self.base / f"viewer-{i}.mjs"
            path.write_text(script)
            result = subprocess.run([node, "--check", str(path)], text=True,
                                    capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
