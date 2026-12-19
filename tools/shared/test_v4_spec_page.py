#!/usr/bin/env python3
"""The published spec contains the current wire and explicit retained grammar."""
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.diagrams = set()
        self.sources = []
        self.terms = set()
        self.in_link = False
        self.active_diagram = None
        self.linked_diagrams = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "article" and "data-source" in attrs:
            self.sources.append(attrs["data-source"])
        if "id" in attrs:
            if attrs["id"] in self.ids:
                raise AssertionError(f"Duplicate anchor {attrs['id']}")
            self.ids.add(attrs["id"])
        if tag == "figure" and "wire-layout" in attrs.get("class", "").split():
            self.active_diagram = attrs["aria-label"]
            self.diagrams.add(self.active_diagram)
        if tag == "a" and "href" in attrs:
            if self.in_link:
                raise AssertionError("Nested link")
            self.in_link = True
            self.links.append(attrs["href"])
            if self.active_diagram:
                self.linked_diagrams.add(self.active_diagram)
            if attrs.get("class") == "term":
                self.terms.add(attrs["href"])

    def handle_endtag(self, tag):
        if tag == "figure":
            self.active_diagram = None
        if tag == "a":
            self.in_link = False


class SpecPage(unittest.TestCase):
    def test_current_and_retained_specifications_have_distinct_anchors(self):
        with tempfile.TemporaryDirectory(dir=Path.home() / "tmp", prefix="imi-v4-spec-") as work:
            output = Path(work) / "spec.html"
            subprocess.run(["uv", "run", "--script", str(ROOT / "tools/imij-wasm/web/site/build-spec-page.py"),
                            str(output)], check=True, capture_output=True)
            text = output.read_text()
            page = Links()
            page.feed(text)
            expected = ["SPEC.md", "SPEC_V4.md", "docs/BYTE_PACK.md",
                        "imij-set/FORMAT.md", "imij-set/extensions.md"]
            expected.extend(str(p.relative_to(ROOT)) for p in (ROOT / "docs/spec").glob("*.md"))
            self.assertCountEqual(page.sources, expected)
            self.assertEqual(page.sources[0], "SPEC.md")
            self.assertIn("?view=all", page.links)
            self.assertIn("#imi-metadata-and-attachments", page.links)
            self.assertIn("v4-overview", page.ids)
            self.assertIn("shared-spec", page.ids)
            self.assertTrue(any(value.startswith("v4-6") for value in page.ids))
            self.assertIn("XXH3-128", text)
            self.assertIn("Typed model definitions", text)
            self.assertIn("Codestream Atlas", text)
            self.assertTrue(any(link.startswith("https://github.com/imazen/imi/blob/main/")
                                for link in page.links))
            self.assertNotIn("https://github.com/imazen/zqi/", text)
            self.assertIn("One selector byte", text)
            self.assertIn("Filter 17 after decompression", text)
            self.assertIn("bits 2–0", text)
            self.assertIn("misa77", text)
            for link in page.links:
                if link.startswith("#"):
                    self.assertIn(link[1:], page.ids, link)
                self.assertNotRegex(link, r"/blob/main/(?:SPEC(?:_V4)?|imij-set/FORMAT|docs/BYTE_PACK)\.md")
            self.assertIn("#term-spatial-tile", page.terms)
            self.assertIn("#imi-calb-calibration-units-and-missing-data", page.terms)
            self.assertIn("#v4-1-3-paged-native-records-and-forward-publication", page.terms)
            self.assertIn("#v4-6-one-index-schema-including-model-definitions", page.terms)
            self.assertIn('class="syn-keyword">if</span>', text)
            self.assertIn('class="syn-type">u8</span>', text)
            self.assertIn('class="syn-number">0x', text)
            leaf = text.split('id="set-leaf-columns"')[1].split('id="set-packed-index-pages"')[0]
            self.assertEqual(leaf.split("<ol>")[1].split("</ol>")[0].count("<li>"), 6)
            self.assertIn('<ol start="7">', leaf)
            self.assertNotIn("#term-slot", leaf)
            self.assertRegex(text, r'href="#v4-1-3-[^"]+" data-terms="[^"]*pIPG')
            self.assertEqual(page.linked_diagrams, page.diagrams)
            for diagram in (
                "Independent byte pack", "Packed page · kind 8",
                "Lossy defaults and reconstruction bias", "Spatial tile · one stored range",
                "Branch descriptor · cumulative suffix",
                "Filter 8 · four rows in 0xE4",
                "Sequence seek · independent fixed-stride records",
            ):
                self.assertIn(diagram, page.diagrams)
            self.assertIn("#pack-minlz-block", page.links)
            self.assertIn("#set-packed-index-pages", page.links)
            self.assertLess(text.index('id="v4-overview"'), text.index('id="shared-spec"'))


if __name__ == "__main__":
    unittest.main()
