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

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "figure" and "wire-layout" in attrs.get("class", "").split():
            self.diagrams.add(attrs["aria-label"])
        if tag == "a" and "href" in attrs:
            self.links.append(attrs["href"])


class SpecPage(unittest.TestCase):
    def test_current_and_retained_specifications_have_distinct_anchors(self):
        with tempfile.TemporaryDirectory(dir=Path.home() / "tmp", prefix="imi-v4-spec-") as work:
            output = Path(work) / "spec.html"
            subprocess.run(["python3", str(ROOT / "tools/imij-wasm/web/site/build-spec-page.py"),
                            str(output)], check=True, capture_output=True)
            text = output.read_text()
            page = Links()
            page.feed(text)
            self.assertIn("v4-overview", page.ids)
            self.assertIn("shared-spec", page.ids)
            self.assertTrue(any(value.startswith("v4-6") for value in page.ids))
            self.assertIn("XXH3-128", text)
            self.assertIn("Typed model definitions", text)
            self.assertIn("Codestream Atlas", text)
            self.assertTrue(any(link.startswith("https://github.com/imazen/imi/blob/main/")
                                for link in page.links))
            self.assertNotIn("https://github.com/imazen/zqi/", text)
            self.assertIn("Tag 2", text)
            self.assertIn("misa77", text)
            for link in page.links:
                if link.startswith(("#v4-", "#pack-", "#set-")):
                    self.assertIn(link[1:], page.ids, link)
            for diagram in (
                "Independent byte pack", "Packed page · kind 8",
                "Lossy defaults and reconstruction bias", "Spatial tile · one stored range",
                "Branch descriptor · cumulative suffix",
                "Sequence seek · independent fixed-stride records",
            ):
                self.assertIn(diagram, page.diagrams)
            self.assertIn("#pack-minlz-block", page.links)
            self.assertIn("#set-packed-index-pages", page.links)
            self.assertLess(text.index('id="v4-overview"'), text.index('id="shared-spec"'))


if __name__ == "__main__":
    unittest.main()
