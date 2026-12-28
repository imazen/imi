#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["markdown-it-py==4.0.0"]
# ///
"""Generates tools/imij-wasm/web/site/spec.html from the image, archive and byte-pack specifications
with inline nested-rectangle wire diagrams and literate spec-proof badges.

Unified spec: diagrams are injected at the relevant spec sections, not in a
separate atlas. Wire examples and proof banner stay at the top as quick reference."""
import html, os, posixpath, re, sys
from markdown_it import MarkdownIt
from pathlib import Path

root = Path(__file__).resolve().parents[4]
# Canonical page origin of the published site (pages are separate from the tile/data origin).
page_origin = os.environ.get("IMI_PAGE_ORIGIN", "https://imi.imazen.org").rstrip("/")
out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "spec.html"

toc = []


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# ═══════════════════════════════════════════════════════════════════════
# Diagram blocks — injected inline at the matching spec heading
# ═══════════════════════════════════════════════════════════════════════

DIAGRAM_CONTAINER = r"""
<div class="wire-box b-file" style="margin:16px 0 24px">
  <div class="wire-label">.imi File</div>
  <div class="wire-row">
    <div class="wire-field b-sig" style="flex:0 0 120px">
      <span class="f-label">Signature</span>
      <span class="f-size">8 bytes</span>
      <code class="f-hex">89 49 4D 49 0D 0A 1A 0A</code>
    </div>
    <div class="wire-field b-len" style="flex:0 0 80px">
      <span class="f-label">header_len</span>
      <span class="f-size">varint</span>
    </div>
    <div class="wire-box b-hdr" style="flex:1 1 260px">
      <a class="wire-label wire-link" href="#imi-1-0-header">Header (§1.0)</a>
      <div class="wire-row">
        <div class="wire-field b-meta" style="flex:0 0 42px">
          <span class="f-label">ver</span>
          <span class="f-size">u8</span>
          <span class="f-val">= 1</span>
        </div>
        <div class="wire-field b-feat" style="flex:0 0 56px">
          <span class="f-label">present</span>
          <span class="f-size">varint</span>
        </div>
        <div class="wire-field b-feat" style="flex:1 1 auto">
          <span class="f-label">fields by present bits</span>
          <span class="f-size">features, coding, sample, channels, ...</span>
        </div>
        <div class="wire-field b-geom" style="flex:0 0 52px">
          <span class="f-label">width</span>
          <span class="f-size">varint</span>
        </div>
        <div class="wire-field b-geom" style="flex:0 0 52px">
          <span class="f-label">height</span>
          <span class="f-size">varint</span>
        </div>
        <div class="wire-field b-rec" style="flex:0 0 62px">
          <span class="f-label">records</span>
          <span class="f-size">id+len*</span>
        </div>
      </div>
    </div>
    <div class="wire-box b-chunk" style="flex:1 1 200px">
      <a class="wire-label wire-link" href="#imi-1-1-chunks">Chunks (§1.1)</a>
      <div class="wire-row">
        <div class="wire-field b-meta" style="flex:0 0 auto">
          <span class="f-label">iCCP</span>
        </div>
        <div class="wire-field b-meta" style="flex:0 0 auto">
          <span class="f-label">eXIf</span>
        </div>
        <div class="wire-field b-data" style="flex:1 1 auto">
          <a class="f-label wire-link" href="#imi-2-data-chunk" style="color:#bbf7d0">DATA</a>
          <span class="f-size">pixel payload</span>
        </div>
        <div class="wire-field b-meta" style="flex:0 0 auto">
          <span class="f-label">uIDX</span>
        </div>
      </div>
    </div>
  </div>
</div>
"""

DIAGRAM_HEADER = r"""
<div class="atlas-note" style="margin:12px 0 16px">The <code>present</code> bitmask says which fields are written. A clear bit means the field takes its immutable default &mdash; <strong>0 bytes on the wire</strong>. An 8-bit sRGB RGB lossless IMI v1 header is just 4 bytes: <code>01 00 W H</code>.</div>
<div class="field-table" style="margin:0 0 24px">
  <div class="ft-row ft-header">
    <span class="ft-bit">Bit</span>
    <span class="ft-name">Field</span>
    <span class="ft-type">Type</span>
    <span class="ft-default">Default</span>
    <span class="ft-desc">Values</span>
  </div>
  <div class="ft-row">
    <span class="ft-bit">&mdash;</span>
    <span class="ft-name"><code>version</code></span>
    <span class="ft-type">u8</span>
    <span class="ft-default">always</span>
    <span class="ft-desc">Always <strong>1</strong> (frozen IMI v1; any other version returns <code>Unsupported</code>)</span>
  </div>
  <div class="ft-row">
    <span class="ft-bit">&mdash;</span>
    <span class="ft-name"><code>present</code></span>
    <span class="ft-type">varint</span>
    <span class="ft-default">always</span>
    <span class="ft-desc">Bitmask of which fields follow</span>
  </div>
  <div class="ft-row b-feat-row">
    <span class="ft-bit">2</span>
    <span class="ft-name"><code>features</code></span>
    <span class="ft-type">LEB128</span>
    <span class="ft-default">none</span>
    <span class="ft-desc">Capability mask, bits 0..21: <a href="#imi-0-1-features">signed/wide samples, lossy, adaptive_models (16), zstd_groups (17), zstd_dict (18), fast_lz (19), parametric_cicp (20), planar (21), ...</a></span>
  </div>
  <div class="ft-row b-cod-row">
    <span class="ft-bit">0</span>
    <span class="ft-name"><code>coding</code></span>
    <span class="ft-type">u8</span>
    <span class="ft-default">0</span>
    <span class="ft-desc"><strong>0</strong> lossless &middot; <strong>1</strong> lossy XYB &middot; <strong>2</strong> lossy QYbr</span>
  </div>
  <div class="ft-row b-pix-row">
    <span class="ft-bit">1</span>
    <span class="ft-name"><code>sample</code></span>
    <span class="ft-type">u8</span>
    <span class="ft-default">0</span>
    <span class="ft-desc">
      <span class="st-baseline">u8<sup>0</sup></span>
      <span class="st-baseline">u16<sup>1</sup></span>
      <span class="st-baseline">f16<sup>2</sup></span>
      <span class="st-baseline">f32<sup>5</sup></span>
      <span class="st-signed">i8<sup>6</sup></span>
      <span class="st-signed">i16<sup>7</sup></span>
      <span class="st-ext">u32<sup>3</sup></span>
      <span class="st-ext">i32<sup>4</sup></span>
      <span class="st-wide">u64<sup>8</sup></span>
      <span class="st-wide">i64<sup>9</sup></span>
      <span class="st-wide">f64<sup>10</sup></span>
    </span>
  </div>
  <div class="ft-row b-pix-row">
    <span class="ft-bit">3</span>
    <span class="ft-name"><code>channels</code></span>
    <span class="ft-type">u8</span>
    <span class="ft-default">3</span>
    <span class="ft-desc">
      <span class="ch-base">Gray<sup>1</sup></span>
      <span class="ch-base">GrayA<sup>2</sup></span>
      <span class="ch-base">RGB<sup>3</sup></span>
      <span class="ch-base">RGBA<sup>4</sup></span>
      <span class="ch-ext">CMYK<sup>5</sup></span>
      <span class="ch-ext">Oklab<sup>6</sup></span>
      <span class="ch-ext">OklabA<sup>7</sup></span>
      <span class="ch-ext">Scalar<sup>8</sup></span>
      <span class="ch-ext">Perceptual<sup>9</sup></span>
      <span class="ch-ext">PerceptualA<sup>10</sup></span>
    </span>
  </div>
  <div class="ft-row">
    <span class="ft-bit">4</span>
    <span class="ft-name"><code>orientation</code></span>
    <span class="ft-type">u8</span>
    <span class="ft-default">1</span>
    <span class="ft-desc">EXIF 1..8</span>
  </div>
  <div class="ft-row">
    <span class="ft-bit">5</span>
    <span class="ft-name"><code>decode_speed</code></span>
    <span class="ft-type">u8</span>
    <span class="ft-default">1</span>
    <span class="ft-desc"><strong>0</strong> compact &middot; <strong>1</strong> balanced &middot; <strong>2</strong> fast &middot; <strong>3</strong> fastest</span>
  </div>
  <div class="ft-row b-col-row">
    <span class="ft-bit">6</span>
    <span class="ft-name"><code>cicp</code></span>
    <span class="ft-type">4&times;u8</span>
    <span class="ft-default">sRGB</span>
    <span class="ft-desc">primaries, transfer, matrix, full_range</span>
  </div>
  <div class="ft-row">
    <span class="ft-bit">7</span>
    <span class="ft-name"><code>sig_bits</code></span>
    <span class="ft-type">C&times;u8</span>
    <span class="ft-default">all</span>
    <span class="ft-desc">Significant bits per channel</span>
  </div>
  <div class="ft-row">
    <span class="ft-bit">8</span>
    <span class="ft-name"><code>alpha_mode</code></span>
    <span class="ft-type">u8</span>
    <span class="ft-default">0</span>
    <span class="ft-desc"><strong>0</strong> straight &middot; <strong>1</strong> premul &middot; <strong>2</strong> opaque &middot; <strong>3</strong> padding</span>
  </div>
</div>
"""

DIAGRAM_CHUNKS = r"""
<div class="grammar-grid" style="margin:16px 0 20px">
  <div class="grammar-card">
    <h4>Chunk Framing</h4>
    <div class="wire-box b-chunk">
      <div class="wire-label">Chunk</div>
      <div class="wire-row">
        <div class="wire-field b-sig" style="flex:0 0 70px">
          <span class="f-label">tag</span>
          <span class="f-size">4 ASCII</span>
        </div>
        <div class="wire-field b-len" style="flex:0 0 70px">
          <span class="f-label">length</span>
          <span class="f-size">varint</span>
        </div>
        <div class="wire-field b-data" style="flex:1">
          <span class="f-label">payload</span>
          <span class="f-size">length bytes</span>
        </div>
      </div>
    </div>
    <div class="tag-case">
      <span class="tc"><strong>1st letter:</strong> <span class="tc-crit">UPPER</span> = critical &middot; <span class="tc-anc">lower</span> = ancillary</span>
      <span class="tc"><strong>2nd:</strong> <span class="tc-crit">UPPER</span> = public &middot; <span class="tc-anc">lower</span> = private</span>
      <span class="tc"><strong>4th:</strong> <span class="tc-crit">UPPER</span> = unsafe to copy &middot; <span class="tc-anc">lower</span> = safe</span>
    </div>
  </div>
  <div class="grammar-card">
    <h4>Record Framing</h4>
    <div class="wire-box b-rec-box">
      <div class="wire-label">Record</div>
      <div class="wire-row">
        <div class="wire-field b-feat" style="flex:0 0 60px">
          <span class="f-label">id</span>
          <span class="f-size">varint</span>
        </div>
        <div class="wire-field b-len" style="flex:0 0 60px">
          <span class="f-label">len</span>
          <span class="f-size">varint</span>
        </div>
        <div class="wire-field b-data" style="flex:1">
          <span class="f-label">payload</span>
          <span class="f-size">len bytes</span>
        </div>
      </div>
    </div>
    <div class="tag-case">
      <span class="tc"><strong>id parity:</strong> <span class="tc-crit">odd</span> = critical (unknown &rarr; Unsupported)</span>
      <span class="tc"><strong>id parity:</strong> <span class="tc-anc">even</span> = ancillary (unknown &rarr; skipped)</span>
      <span class="tc">IDs strictly increase within each list</span>
    </div>
  </div>
</div>
<div class="chunk-catalog" style="margin:0 0 24px">
  <h4>Known Chunk Tags</h4>
  <div class="cc-grid">
    <div class="cc-item cc-crit"><code>DATA</code> <span>Pixel payload (exactly once)</span></div>
    <div class="cc-item cc-anc"><code>iCCP</code> <span>ICC color profile</span></div>
    <div class="cc-item cc-anc"><code>eXIf</code> <span>Exif metadata</span></div>
    <div class="cc-item cc-anc"><code>xMPp</code> <span>XMP packet</span></div>
    <div class="cc-item cc-anc"><code>mDCv</code> <span>ST 2086 mastering display</span></div>
    <div class="cc-item cc-anc"><code>dWHI</code> <span>Diffuse white luminance</span></div>
    <div class="cc-item cc-anc"><code>cLLI</code> <span>Content light levels</span></div>
    <div class="cc-item cc-crit"><code>pRVW</code> <span>Preview (nested .imi)</span></div>
    <div class="cc-item cc-crit"><code>gMAP</code> <span><a href="#imi-1-2-gain-map-gmap">Gain map</a> (ISO 21496-1)</span></div>
    <div class="cc-item cc-crit"><code>aNIM</code> <span><a href="#imi-1-3-frames-and-pages-anim-fram">Animation / pages</a> control</span></div>
    <div class="cc-item cc-crit"><code>fRAM</code> <span>Further frame / page</span></div>
    <div class="cc-item cc-anc"><code>cSUM</code> <span><a href="#imi-1-4-file-checksum-csum">File checksum</a> (XXH3-128)</span></div>
    <div class="cc-item cc-anc"><code>pSUM</code> <span><a href="#imi-1-4-1-decoded-bitmap-checksum-psum">Decoded bitmap</a> XXH3-128 digest &mdash; verifies exact pixel decode</span></div>
    <div class="cc-item cc-anc"><code>cALB</code> <span><a href="#imi-calb-calibration-units-and-missing-data">Calibration</a> &amp; units (v1)</span></div>
    <div class="cc-item cc-anc"><code>cATG</code> <span>Category / label lookup tables (v1)</span></div>
    <div class="cc-item cc-anc"><code>aXES</code> <span>Physical axis scales &amp; units</span></div>
    <div class="cc-item cc-anc"><code>cORD</code> <span>Spatial / spectral coordinates</span></div>
    <div class="cc-item cc-anc"><code>sMDT</code> <span>Structured CBOR/JSON metadata</span></div>
    <div class="cc-item cc-anc"><code>kVAL</code> <span>Typed key-value attributes</span></div>
    <div class="cc-item cc-anc"><code>uIDX</code> <span>Trailing spatial tile &amp; group directory (final chunk)</span></div>
  </div>
</div>
"""

DIAGRAM_LOSSLESS = r"""
<div class="wire-box b-data-outer" style="margin:16px 0 20px">
  <div class="wire-label">DATA Chunk &mdash; IMI v1 Numeric / Lossless Groups</div>
  <div class="wire-row" style="flex-wrap:wrap; gap:6px">
    <div class="wire-box b-head" style="flex:1 1 100%">
      <div class="wire-label">Setup &amp; Directory Placement</div>
      <div class="wire-row">
        <div class="wire-field b-meta" style="flex:0 0 auto">
          <span class="f-label">tile geometry</span>
          <span class="f-size">stripe rows, col groups</span>
        </div>
        <div class="wire-field b-rec" style="flex:1">
          <span class="f-label">immutable setup &amp; shared banks</span>
          <span class="f-size">near-lossless bounds, Zstd dict, template-palette/value-table models, integrity policy</span>
        </div>
      </div>
    </div>
    <div class="wire-box b-stripe" style="flex:1 1 30%">
      <div class="wire-label">Baseline &middot; rANS / Models</div>
      <div class="wire-row" style="flex-wrap:wrap;gap:4px">
        <div class="wire-field b-pred" style="flex:1 1 100%">
          <a class="f-label wire-link" href="#imi-2-1-channel-maps" style="color:#c7d2fe">Baseline / ClusteredRes / Nctx</a>
          <span class="f-size">predictors, palettes, value tables</span>
        </div>
        <div class="wire-field b-rans" style="flex:1 1 100%">
          <a class="f-label wire-link" href="#imi-3-entropy-coding-interleaved-rans" style="color:#f5d0fe">16-lane SIMD rANS</a>
          <span class="f-size">tightest density (~5&ndash;6 bpp)</span>
        </div>
      </div>
    </div>
    <div class="wire-box b-stripe" style="flex:1 1 30%">
      <div class="wire-label">Filtered samples &middot; one selector byte</div>
      <div class="wire-row">
        <div class="wire-field b-pred" style="flex:5">
          <a class="f-label wire-link" href="#v4-12-3-shared-byte-filters">Filter ID</a>
          <span class="f-size">bits 7–3</span>
        </div>
        <div class="wire-field b-feat" style="flex:3">
          <a class="f-label wire-link" href="#v4-12-byte-filtered-groups">Method</a>
          <span class="f-size">bits 2–0</span>
        </div>
      </div>
      <div class="wire-field b-data"><span class="f-label">Zstd · MinLZ · misa77</span>
        <span class="f-size">one compressed body</span></div>
    </div>
  </div>
</div>
"""

DIAGRAM_LOSSY = r"""
<div class="wire-box b-data-outer b-lossy-outer" style="margin:16px 0 24px">
  <div class="wire-label">DATA Chunk &mdash; Lossy</div>
  <div class="wire-row" style="flex-wrap:wrap; gap:6px">
    <div class="wire-box b-head" style="flex:1 1 100%">
      <a class="wire-label" href="#v4-2-2-lossy-setup">Lossy setup · selected fields</a>
      <div class="wire-row">
        <div class="wire-field b-meta" style="flex:0 0 auto">
          <span class="f-label">tile geometry</span>
        </div>
        <div class="wire-field b-cod" style="flex:0 0 auto">
          <span class="f-label">entropy</span>
        </div>
        <div class="wire-field b-cod" style="flex:0 0 auto">
          <span class="f-label">quantizer</span>
        </div>
        <div class="wire-field b-rec" style="flex:1">
          <span class="f-label">block control, settings, coverage, banks, planes and records</span>
        </div>
      </div>
    </div>
    <div class="wire-box b-dc-nest" style="flex:1 1 45%">
      <div class="wire-label">DC groups</div>
      <div class="wire-row" style="flex-wrap:wrap;gap:4px">
        <div class="wire-field b-pred" style="flex:1 1 100%">
          <span class="f-label">8&times;8 block means &rarr; lossless image</span>
        </div>
        <div class="wire-field b-rans" style="flex:1 1 100%">
          <span class="f-label">16-lane rANS coded DC</span>
        </div>
      </div>
    </div>
    <div class="wire-box b-ac" style="flex:1 1 45%">
      <div class="wire-label">AC Units</div>
      <div class="wire-row" style="flex-wrap:wrap;gap:4px">
        <div class="wire-field b-cod" style="flex:1 1 100%">
          <span class="f-label">coefficients: RunLevel rANS or SplitHuf</span>
        </div>
        <div class="wire-field b-feat" style="flex:1 1 100%">
          <span class="f-label">per-block 8&times;8 / adaptive 4&times;4 transform</span>
        </div>
      </div>
    </div>
    <div class="wire-box b-alpha-nest" style="flex:1 1 40%">
      <div class="wire-label">Alpha Units (if RGBA/GrayA/OklabA)</div>
      <div class="wire-row">
        <div class="wire-field b-pred" style="flex:1">
          <span class="f-label">lossless alpha groups</span>
        </div>
      </div>
    </div>
    <div class="wire-box b-exact-nest" style="flex:1 1 40%">
      <div class="wire-label">Exact Units (if exact_blocks)</div>
      <div class="wire-row">
        <div class="wire-field b-feat" style="flex:1">
          <span class="f-label">lossless recovery of selected blocks</span>
        </div>
      </div>
    </div>
  </div>
</div>
"""

DIAGRAM_RANS = r"""
<div class="detail-box" style="margin:16px 0 24px">
  <h4>16-Lane Interleaved rANS</h4>
  <p>16 independent rANS state machines are interleaved so a single <strong>AVX-512 register</strong> (or two AVX2 / four NEON registers) decodes all 16 lanes in lockstep. Each lane refills from the bitstream independently &mdash; no serial bit-level dependencies.</p>
  <div class="wire-box b-rans-detail">
    <div class="wire-label">rANS Stream Layout</div>
    <div class="wire-row">
      <div class="wire-field b-rans" style="flex:0 0 80px">
        <span class="f-label">table</span>
        <span class="f-size">CDF entries</span>
      </div>
      <div class="wire-field b-rans-lane" style="flex:1">
        <span class="f-label">lane 0</span>
      </div>
      <div class="wire-field b-rans-lane" style="flex:1">
        <span class="f-label">lane 1</span>
      </div>
      <div class="wire-field b-rans-lane" style="flex:1">
        <span class="f-label">lane 2</span>
      </div>
      <div class="wire-field b-rans-lane-etc" style="flex:0 0 30px">
        <span class="f-label">&hellip;</span>
      </div>
      <div class="wire-field b-rans-lane" style="flex:1">
        <span class="f-label">lane 15</span>
      </div>
    </div>
  </div>
</div>
"""

DIAGRAM_IMIJSET = r"""
<div class="wire-box b-archive" style="margin:16px 0 16px">
  <div class="wire-label">.imijset File</div>
  <div class="wire-row">
    <div class="wire-box b-btree" style="flex:1 1 60%">
      <div class="wire-label">B-Tree Pages</div>
      <div class="wire-row">
        <div class="wire-field b-data" style="flex:1">
          <span class="f-label">leaf pages</span>
          <span class="f-size">.imi blobs by key</span>
        </div>
        <div class="wire-field b-meta" style="flex:0 0 auto">
          <span class="f-label">internal pages</span>
        </div>
      </div>
    </div>
    <div class="wire-field b-commit" style="flex:0 0 160px">
      <span class="f-label">Tail Commit (v3)</span>
      <span class="f-size">self-len + 16 B trailer</span>
      <span class="f-val">root, prev hash, gen</span>
      <span class="f-label" style="color:#4ade80;font-weight:700">full-width digest</span>
    </div>
  </div>
</div>
<div class="detail-box" style="margin:0 0 16px;padding:10px 16px">
  <strong style="color:#4ade80">Tamper-evident v3</strong> integrity: each variable-length footer (<code>IMIJSET\x03</code>, 68–1024 B + 16 B EOF trailer) stores full-width digests (<code>XXH3-128</code>, <code>BLAKE3-256</code>, <code>SHA-256/384/512</code>, or custom named <code>algo_id = 255</code>), names the root page digest, and hash-chains the previous generation's footer. Pages and blobs are checked as they are read; opening does not verify every descendant. Historical <code>IMIJSET\x01</code> (80 B) and retired <code>IMIJSET\x02</code> (136 B) footers fail closed; rewrite v2 archives to v3 with <code>imij-set upgrade-v2</code>.
</div>
<div class="wire-box b-morton" style="margin:0 0 24px">
  <div class="wire-label">Key 0: Pyramid Catalog (IMIJPAT\x01)</div>
  <div class="wire-row">
    <div class="wire-field b-sig" style="flex:0 0 100px">
      <span class="f-label">magic</span>
      <code class="f-hex">IMIJPAT\x01</code>
    </div>
    <div class="wire-field b-geom" style="flex:1">
      <span class="f-label">level descriptors</span>
      <span class="f-size">divisor, dims, tile size, order (Row/Morton), base_key, key_count</span>
    </div>
  </div>
  <p class="atlas-note" style="margin:8px 0 0;padding:0 8px">Spatial access: <code>base_key + morton_2d(tx, ty)</code> clusters 2D viewports into contiguous leaf ranges for O(log n) lookups.</p>
</div>
"""

def wire(label, *rows):
    """Use the spec's wire fields for ordered layouts and validation steps."""
    out = [f'<figure class="wire-box b-file wire-layout" aria-label="{html.escape(label)}">',
           f'<figcaption class="wire-label">{html.escape(label)}</figcaption>']
    for fields in rows:
        out.append('<div class="wire-row">')
        for color, field, detail in fields:
            out.append(f'<div class="wire-field b-{color}"><span class="f-label">'
                       f'{html.escape(field)}</span><span class="f-size">'
                       f'{html.escape(detail)}</span></div>')
        out.append('</div>')
    out.append('</figure>')
    return "\n".join(out)


PACK_DIAGRAMS = {
    "pack-bounded-byte-packing": wire("Independent byte pack",
        (("feat", "Method", "u8"),
         ("len", "Decoded length", "canonical ULEB128"), ("data", "Byte payload", "rest of record")),
        (("meta", "0 · Stored", "raw bytes"),
         ("feat", "2 · Zstd", "one frame"), ("feat", "3 · MinLZ", "one block"))),
    "pack-zstandard-frame": wire("Zstandard frame",
        (("sig", "Magic", "28 b5 2f fd"), ("feat", "Descriptor", "flags"),
         ("len", "Window / dictionary / size", "see H_ZSTD_DICT for group use"),
         ("data", "Blocks", "last flag ends the frame"))),
    "pack-minlz-block": wire("MinLZ v1.1 block",
        (("sig", "Block marker", "00"), ("len", "Decoded size", "match enclosing record"),
         ("data", "Block body", "Literal, Classic or SIMD"))),
    "pack-misa77-stream": wire("misa77 v0.9.0 stream",
        (("meta", "Header", "8 bytes · includes decoded size"),
         ("data", "One stream", "Fast-LZ · Light, Heavy or Entropy"))),
}

V4_HEADING_DIAGRAMS = {
    "v4-1-version-boundary-and-unchanged-parts": wire("Image interpretation",
        (("sig", "IMI signature", "89 49 4D 49 0D 0A 1A 0A"), ("meta", "Version 1 header", "samples + required features"),
         ("geom", "DATA payload", "setup + placement + ordered objects"))),
    "v4-1-1-plane-set-composition": wire("Plane composition",
        (("data", "Primary IMI", "native image"), ("data", "pREC + pIPG", "paged plane records"),
         ("meta", "pIDX", "plane directory"), ("len", "sLOC", "footer locates pIDX"))),
    "v4-1-2-native-image-views": wire("Native view request",
        (("meta", "Descriptor", "storage + interpretation"), ("geom", "Requested rectangle + planes", "sample-space geometry"),
         ("data", "Selected native records", "decode into the requested view"))),
    "v4-1-3-paged-native-records-and-forward-publication": wire("Paged native plane records",
        (("data", "Forward plane records", "physical order"), ("meta", "pIPG", "bounded index pages"),
         ("len", "pIDX + sLOC", "page references + locator"))),
    "v4-1-4-reconstructed-floating-point-guarantees": wire("Floating-point reconstruction",
        (("data", "Original samples", "input to the channel map"), ("feat", "Numeric policy", "exact or declared quantization"),
         ("data", "Reconstructed samples", "verify declared error bound"))),
    "v4-2-payload-setup": wire("DATA setup",
        (("feat", "Payload tag", "coding family"), ("meta", "Setup", "geometry, settings, model and check controls"),
         ("data", "Objects", "selected grammar"))),
    "v4-2-1-numeric-setup": wire("Numeric setup",
        (("geom", "Geometry", "group size and layout"), ("feat", "Numeric settings", "representation + coding"),
         ("data", "Independent groups", "ordered samples"))),
    "v4-2-2-lossy-setup": wire("Lossy setup records and dequantization",
        (("meta", "Lossy setup", "geometry, coder, quantizer, control, DC, settings, banks, planes"),
         ("feat", "Matrices 0 and 1", "XYB (0) or QYbr (1) with deterministic nonlinear distance law"),
         ("data", "Dequantize coefficients", "direct q * step * AAN before inverse transform"))),
    "v4-3-one-settings-grammar": wire("Settings resolution",
        (("meta", "Payload defaults", "base"), ("meta", "Reusable setting", "selected by ID"),
         ("feat", "Group overrides", "local"), ("feat", "Cell overrides", "local"))),
    "v4-3-1-joint-partition-and-4-4-range-form": wire("Partition and local range",
        (("geom", "Partition form", "settings resolve geometry"), ("len", "Cell range", "bounded coordinates"),
         ("data", "Cell coding", "resolved plane plans"))),
    "v4-4-one-model-definition-and-one-model-id-at-use": wire("Model definition and use",
        (("meta", "Define model", "typed ID + lifetime + table"), ("feat", "Select model ID", "at group use"),
         ("data", "Entropy stream", "uses immutable table"))),
    "v4-5-one-authority-for-dc-geometry-and-unit-identity": wire("Unit identity and geometry",
        (("geom", "Setup geometry", "derive legal grid"), ("feat", "Object identity", "select grid position"),
         ("data", "DC and component groups", "validate role + extent"))),
    "v4-5-1-spatial-tiles-and-physical-order": wire("Spatial tile · one stored range",
        (("feat", "65 · Begin", "tile ID + optional exact-block plan"), ("data", "Child objects", "independent decode groups and models"),
         ("feat", "67 · End", "tile ID + encoded bytes + child count + declared checks"))),
    "v4-5-2-work-admission": wire("Work admission",
        (("len", "Stored extent", "checked arithmetic"), ("geom", "Derived output", "admit space + work"),
         ("data", "Group decode", "cancellation checkpoints"))),
    "v4-6-one-index-schema-including-model-definitions": wire("Image directory",
        (("feat", "Placement", "0 none / 1 tail / 2 front"), ("meta", "Image directory", "object + tile identities"),
         ("len", "Offset + extent", "points to physical records"), ("data", "Fetch", "reconcile object framing"))),
    "v4-6-1-counted-scoped-checks": wire("Counted scoped checks",
        (("meta", "Check declarations", "scope (group/tile/object/encoded-tile) + HashAlgorithm"), ("len", "Counted results", "bounded envelope"),
         ("data", "Verified content", "encoded bytes or reconstructed sample scope"))),
    "v4-7-decoder-structure-and-resource-contract": wire("Decoder admission",
        (("meta", "Parsed setup", "version and DATA feature checks"), ("len", "Bounded object", "admit work + storage"),
         ("data", "Decode / publish", "verify required checks"))),
    "v4-12-byte-filtered-groups": wire("One selector byte",
        (("pred", "Filter ID", "bits 7–3 · 0 to 24"), ("feat", "Method", "bits 2–0 · 2 Zstd / 3 MinLZ / 4 misa77"))),
    "v4-12-1-setup-and-group-boundaries": wire("Group boundaries",
        (("geom", "Unit ID", "varint"), ("feat", "Selector", "1 byte"), ("data", "Compressed body", "one frame, block or stream"),
         ("meta", "Pixel checks", "if declared"))),
    "v4-12-2-zstd-frames": wire("One Zstd frame",
        (("feat", "Magic + descriptor", "single segment"), ("meta", "Dictionary ID", "optional"), ("len", "Content size", "filtered bytes"),
         ("data", "Blocks", "through final block"))),
    "v4-12-3-shared-byte-filters": wire("Filter 15 after decompression",
        (("len", "Colors minus one", "1 byte"), ("meta", "Palette", "3 bytes per color"),
         ("data", "Packed indices", "row-aligned · empty for one color"))),
    "v4-row-prediction": wire("Filter 8 · four rows in 0xE4",
        (("pred", "11 · MED", "bits 7–6 · row 3"), ("feat", "10 · Up", "bits 5–4 · row 2"),
         ("geom", "01 · Sub", "bits 3–2 · row 1"), ("data", "00 · None", "bits 1–0 · row 0"))),
    "v4-decoder-limits": wire("Filter-group admission",
        (("meta", "Declared format", "check Zstd or Fast-LZ method"), ("len", "Filtered byte count", "cap before allocation"),
         ("data", "Expand + invert", "validate exact output"))),
}


# Heading slug → diagram HTML to inject after it
HEADING_DIAGRAMS = {
    "imi-typed-map": wire("Typed attributes",
        (("feat", "Filename flag", "0 or 1"), ("meta", "Optional filename", "varint length + UTF-8"),
         ("len", "Attribute count", "varint"), ("data", "Key, type and value", "repeat in key order"))),
    "imi-binding-a-target": wire("Archive attachment or score reference",
        (("feat", "Digest algorithm", "1 byte"), ("meta", "Target key", "u64"),
         ("len", "Blob length", "u64"), ("data", "Complete digest", "algorithm width"))),
    "imi-1-container": DIAGRAM_CONTAINER,
    "imi-1-0-header": DIAGRAM_HEADER,
    "imi-1-1-chunks": DIAGRAM_CHUNKS,
    "imi-2-data-chunk": DIAGRAM_LOSSLESS,
    "imi-2-8-lossy-quantization-and-matrices-0-and-1": DIAGRAM_LOSSY,
    "imi-3-entropy-coding-interleaved-rans": DIAGRAM_RANS,
    "imi-0-primitives-features-and-profiles": wire("Interpretation before payload",
        (("meta", "Primitive values", "varints and byte order"), ("feat", "Required features", "capability admission"),
         ("geom", "Profile", "covered syntax"))),
    "imi-1-2-gain-map-gmap": wire("Gain-map composition",
        (("data", "Base raster", "DATA samples"), ("meta", "gMAP parameters", "mapping and display range"),
         ("data", "Gain-map raster", "associated samples"))),
    "imi-1-3-frames-and-pages-anim-fram": wire("Frames and pages",
        (("data", "Primary image", "canvas and first item"), ("meta", "aNIM", "v1 sequence control chunk"),
         ("geom", "fRAM", "item controls and earlier reference"), ("data", "Nested image", "next selected item"))),
    "imi-1-4-file-checksum-csum": wire("Encoded-byte verification",
        (("meta", "cSUM policy", "algorithm + piece layout"), ("data", "Covered file bytes", "declared spans"),
         ("feat", "Piece digests", "verify covering pieces"))),
    "imi-1-4-1-decoded-bitmap-checksum-psum": wire("Reconstructed sample verification",
        (("meta", "pSUM declaration", "algorithm and raster scope"), ("data", "Canonical raster", "reconstructed samples"),
         ("feat", "Digest", "compare after reconstruction"))),
    "imi-1-5-science-records-calb-axes-cord-smdt-catg": wire("Science records and native samples",
        (("meta", "cALB + aXES + cORD", "calibration, axes and coordinates"),
         ("meta", "sMDT + cATG", "structured metadata and categories"), ("data", "Native DATA", "stored sample values"))),
    "imi-2-1-channel-maps": wire("Channel maps",
        (("data", "Coded values", "per channel map"), ("meta", "Selected map", "interpret stored values"),
         ("data", "Sample values", "native output"))),
    "imi-2-2-slots": wire("Slots",
        (("meta", "Slot roles", "channel representation"), ("data", "Slot payloads", "coded values"))),
    "imi-2-3-stripes-and-lanes": wire("Stripe lanes",
        (("geom", "Image rows", "one stripe"), ("geom", "Lane partition", "independent scan regions"),
         ("data", "Lane samples", "reconstruct in order"))),
    "imi-2-4-stripe-layout": wire("Stripe layout",
        (("meta", "Stripe controls", "geometry and model selection"), ("data", "Lane payloads", "bounded coded streams"))),
    "imi-2-4-1-adaptive-color-stripes-feature-adaptive-color": wire("Adaptive color",
        (("feat", "Selected transform", "stripe declaration"), ("data", "Coded channels", "invert to image samples"))),
    "imi-2-5-palette-stripes": wire("Palette stripe",
        (("meta", "Palette", "sample tuples"), ("data", "Indices", "choose tuples"))),
    "imi-2-6-near-lossless-images-feature-near-lossless": wire("Near-lossless samples",
        (("meta", "Error bound", "declared sample-space limit"), ("data", "Bounded reconstruction", "spatial coding"),
         ("feat", "Required exact components", "preserve exact values"))),
    "imi-2-7-unit-records-v4-data-framing": wire("Framed DATA unit",
        (("feat", "Kind", "ULEB128"), ("len", "Body length", "ULEB128"),
         ("data", "Unit body", "role-specific grammar"), ("meta", "Checks", "as declared"))),
    "imi-2-9-superblocks-feature-superblocks": wire("Superblock",
        (("geom", "Superblock geometry", "partition layout"), ("data", "Local blocks", "individual coded components"))),
    "imi-2-11-small-transforms-feature-small-transforms": wire("Small transforms",
        (("geom", "Block partition", "resolve each plane plan"), ("data", "Local coefficients", "inverse transform"))),
    "imi-2-14-template-palette-stripes-feature-template-palettes": wire("Template palette",
        (("meta", "Stripe palette", "exact sample tuples"), ("data", "Template and exception tokens", "reconstruct indices"))),
    "imi-4-reconstruction": wire("Reconstruction",
        (("data", "Coded samples", "decoded lane values"), ("geom", "Inverse map and prediction", "arithmetic contract"),
         ("data", "Native raster", "declared sample representation"))),
    "imi-unit-index-for-streaming-writers-2026-10-11": wire("uIDX positional access",
        (("meta", "Image directory", "front or tail"), ("len", "Unit range", "offset + extent"),
         ("data", "Selected independently framed unit", "validate before use"))),
}

SET_HEADING_DIAGRAMS = {
    "set-imij-set-version-3-tamper-evident-versioned-archive": DIAGRAM_IMIJSET,
    "set-commit-footer": wire("Archive footer · IMIJSET 03 (variable full-width, 68..=1024 B)",
        (("len", "End + previous end", "16 B"), ("len", "Root offset + stored length", "16 B"),
         ("geom", "Entries + generation + level", "17 B"), ("feat", "Algo spec (1..=5 or 255+name)", "1..67 B")),
        (("meta", "Full root_page_digest", "width B"), ("meta", "Full prev_footer_digest (gen > 1)", "0 or width B"),
         ("data", "Optional commit_meta (off+len+digest)", "0 or 16+width B")),
        (("meta", "Full footer_digest = H(body || trailer)", "width B"),
         ("sig", "IMIJSET 03 + footer_len + flags", "16 B EOF trailer"))),
    "set-index-pages": wire("Direct page",
        (("feat", "Kind", "u8 · leaf 0/2/7/9 or branch 6"), ("geom", "Level", "u8"), ("len", "Count", "u16"),
         ("data", "Page body", "leaf columns or kind-6 branch descriptors"))),
    "set-branch-child-descriptors": wire("Branch descriptor · kind 6",
        (("len", "Max key, offset, length", "24 B"), ("meta", "Complete child digest", "algorithm width"),
         ("geom", "Width/height bounds", "16 B"), ("geom", "CICP bounds", "8 B"),
         ("geom", "Filename bounds", "32 B"))),
    "set-leaf-columns": wire("Leaf columns",
        (("len", "Column lengths", "6, 8, or 9 ULEB128s"), ("geom", "Keys + offsets + lengths + prefixes", "four columns"),
         ("meta", "Digests + summaries", "two columns"), ("data", "CICP + metadata + tombstone flags", "optional extra columns"))),
    "set-packed-index-pages": wire("Packed page · kind 8",
        (("feat", "08", "page kind"), ("feat", "03", "MinLZ pack method"),
         ("len", "Decoded length", "canonical ULEB128 · ≤ 65,536 B"), ("data", "One MinLZ block", "starts with 00")),
        (("meta", "Verify stored range and digest", "parent or root footer"),
         ("data", "Expand direct page", "validate original kind, level and bounds"))),
    "set-governed-held-out-scopes": wire("Governed scope",
        (("meta", "Outer archive entry", "scope binding"), ("meta", "Inner directory", "scope images and related data"),
         ("data", "Scope blob", "independent ranges"))),
    "set-appending-time-travel-and-scale": wire("Hash-chained append generations",
        (("data", "Gen 1 segment", "blobs and pages"), ("meta", "Footer 1", "root_digest_1"),
         ("data", "Gen 2 segment", "inserts, updates, tombstones"), ("meta", "Footer 2", "prev_footer_digest = H(Footer 1)")),
        (("meta", "Time-travel open", "verify chain back to target gen/commit"),
         ("data", "O(delta) diff_generations", "compare leaf imij.digest.* without decoding blobs"))),
    "set-optional-sequence-seek-blob": wire("Sequence seek · independent fixed-stride records",
        (("meta", "Image metadata binding (BlobRef)", "algo (1 B) + key + length (16 B) + complete digest"),
         ("meta", "IMIJSEQ 05 header", "96 B · image identity + count + suffix width (0/16/32)")),
        (("geom", "fRAM offset + length + prior ordinal", "24 B"), ("meta", "Reference digest prefix", "32 B"),
         ("feat", "Flags and fRAM prefix length", "8 B"), ("meta", "Reference digest suffix", "0 / 16 / 32 B"),
         ("feat", "Ordinal-bound record digest", "32 B"))),
    "set-optional-flat-pyramid-catalog-imijpat-x01": wire("Flat pyramid catalog",
        (("sig", "IMIJPAT 01", "catalog identity"), ("geom", "Levels and grid", "spatial keys"),
         ("data", "Tile entries", "address their encoded blobs"))),
    "set-container-upgrade-contract": wire("Container upgrade",
        (("meta", "Read generations", "resolve latest entries"), ("data", "Copy blobs exactly", "retain sidecar bindings"),
         ("meta", "Rebuild index and footer", "current wire"))),
    "set-iqa-browser-catalog-profile": wire("Browser catalog",
        (("meta", "Catalog entries", "names and summaries"), ("len", "Pinned archive ranges", "selected image and score blobs"),
         ("data", "Native decode", "selected image samples"))),
}


# Parse each source once. Keep its GitHub fragments and the published page IDs
# separate so that Markdown links work both in the repository and on this page.
def highlight(code, _language, _attrs):
    def paint(match):
        return f'<span class="syn-{match.lastgroup}">{html.escape(match[0])}</span>'

    return "".join(paint(m) if m.lastgroup else html.escape(m[0]) for m in re.finditer(
        r'(?P<comment>//[^\n]*|#[^\n]*)|(?P<string>"[^"\n]*")'
        r'|(?P<keyword>\b(?:if|else|then|for|in|while|return|repeat|until|let|match|case|mut)\b)'
        r'|(?P<type>\b(?:[uif](?:8|16|32|64|128)|u?varint|ULEB128|LEB128|bool|bytes)\b)'
        r'|(?P<number>\b(?:0x[\da-fA-F]+|\d+(?:\.\d+)?)\b)|(?P<op>==|!=|<=|>=|:=|=|->)'
        r'|[^#"/\w=<>!:\-]+|\w+|.', code))


md = MarkdownIt("commonmark", {"html": False, "highlight": highlight}).enable("table")
# The prefixes keep published deep links stable when a rule changes chapters.
documents = {
    "SPEC.md": "guide",
    "imij-set/FORMAT.md": "set",
    "docs/spec/metadata.md": "imi",
    "imij-set/extensions.md": "set",
    "docs/spec/container.md": "imi",
    "docs/spec/primitives.md": "imi",
    "SPEC_V1.md": "v4",
    "docs/spec/streaming.md": "imi",
    "docs/spec/planes.md": "v4",
    "docs/spec/sequences.md": "imi",
    "docs/spec/science.md": "imi",
    "docs/spec/bounds.md": "v4",
    "docs/spec/numeric.md": "v4",
    "docs/spec/lossless.md": "imi",
    "docs/spec/special.md": "imi",
    "docs/spec/filters.md": "v4",
    "docs/spec/zstd.md": "v4",
    "docs/spec/byte-filters.md": "v4",
    "docs/spec/settings.md": "v4",
    "docs/spec/transforms.md": "imi",
    "docs/spec/entropy.md": "imi",
    "docs/spec/byte-pack.md": "pack",
    "docs/spec/misa77.md": "misa",
    "docs/spec/integrity.md": "imi",
    "docs/spec/scopes.md": "v4",
    "docs/spec/bundle.md": "imi",
    "docs/spec/encoder.md": "imi",
}
diagrams = HEADING_DIAGRAMS | V4_HEADING_DIAGRAMS | PACK_DIAGRAMS | SET_HEADING_DIAGRAMS
parsed = {}
anchors = {}
titles = {}
for path, prefix in documents.items():
    tokens = parsed[path] = md.parse((root / path).read_text(encoding="utf-8"))
    for i, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        heading = tokens[i + 1]
        title = heading.content
        anchor = prefix + "-" + slugify(title)
        if anchor in titles:
            raise ValueError(f"Duplicate heading: {anchor}")
        fragment = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        anchors[path, fragment] = anchor
        anchors.setdefault((path, ""), anchor)
        token.attrSet("id", anchor)
        if heading.children[-1].type == "text":
            heading.children[-1].content = re.sub(r" \(\d{4}-\d\d-\d\d\)$", "", heading.children[-1].content)
        titles[anchor] = re.sub(r" \(\d{4}-\d\d-\d\d\)$", "", title.replace("`", ""))


def destination(start):
    matches = [key for key in titles if key == start or key.startswith(start + "-")]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous or missing heading {start}: {matches}")
    return matches[0]


def source_link(path, url):
    if url.startswith(("https://", "http://")):
        return url
    target, _, fragment = url.partition("#")
    file = posixpath.normpath(posixpath.join(posixpath.dirname(path), target)) if target else path
    if file in parsed:
        return "#" + anchors[file, fragment]
    return "https://github.com/imazen/imi/blob/main/" + file + ("#" + fragment if fragment else "")


def render_markdown(path):
    tokens = parsed[path]
    for i, token in enumerate(tokens):
        if token.type == "inline":
            for child in token.children:
                if child.type == "link_open":
                    child.attrSet("href", source_link(path, child.attrGet("href")))
                elif child.type == "image":
                    src = child.attrGet("src") or ""
                    if not src.startswith(("https://", "http://")):
                        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), src))
                        child.meta["svg_path"] = resolved
        elif token.type == "heading_open":
            anchor = token.attrGet("id")
            level = int(token.tag[1])
            title = titles[anchor]
            toc.append((level, title, anchor))
            token.tag = tokens[i + 2].tag = f"h{level + 1}"
        elif token.type == "heading_close":
            token.meta["after"] = diagrams.get(anchor, "")
    return md.renderer.render(tokens, md.options, {})


def close_heading(renderer, tokens, idx, options, env):
    anchor = tokens[idx - 2].attrGet("id")
    return (f' <a class="permalink" aria-label="Link to this section" href="#{anchor}">#</a>'
            f'</{tokens[idx].tag}>\n' + tokens[idx].meta["after"])


svg_counter = 0


def render_image(renderer, tokens, idx, options, env):
    global svg_counter
    token = tokens[idx]
    svg_rel = token.meta.get("svg_path", "")
    alt = token.content or ""
    if svg_rel.endswith(".svg"):
        svg_file = root / svg_rel
        if svg_file.is_file():
            svg_counter += 1
            prefix = f"svg-{slugify(svg_file.stem)}-{svg_counter}-"
            raw = svg_file.read_text(encoding="utf-8")
            raw = re.sub(r"<\?xml[^>]*\?>\s*", "", raw).strip()
            raw = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{prefix}{m.group(1)}"', raw)
            raw = re.sub(r'url\(#([^)]+)\)', lambda m: f'url(#{prefix}{m.group(1)})', raw)
            raw = re.sub(
                r'\baria-labelledby="([^"]+)"',
                lambda m: 'aria-labelledby="' + " ".join(prefix + tok for tok in m.group(1).split()) + '"',
                raw,
            )
            return (
                f'<figure class="spec-svg-diagram" aria-label="{html.escape(alt)}">'
                f'{raw}'
                f'<figcaption>{html.escape(alt)}</figcaption>'
                f'</figure>'
            )
    return renderer.renderToken(tokens, idx, options, env)


md.add_render_rule("heading_close", close_heading)
md.add_render_rule("image", render_image)
md.add_render_rule("softbreak", lambda *_: " ")
md.add_render_rule("table_open", lambda *_: '<div class="table-wrap"><table>\n')
md.add_render_rule("table_close", lambda *_: '</table></div>\n')
if missing := diagrams.keys() - titles.keys():
    raise ValueError(f"Diagrams without matching headings: {sorted(missing)}")
rendered = {path: render_markdown(path) for path in documents}
toc.extend([(1, "Image layout diagram", "v4-overview"),
            (1, "Wire examples by image type", "diag-examples")])


# A term goes to a short explanation with a next step. A field name goes
# straight to its layout. Aliases also participate in the contents search.
terms = [
    ("MED", "Median edge detector. It limits the gradient prediction to the range between the bytes immediately above and to the left.", "v4-row-prediction"),
    ("AQ", "Adaptive quantization changes the AC step size for each block according to a code in the DC image.", "imi-2-8-lossy"),
    ("Seed bank|seed banks", "A built-in set of tables that a model can select by ID instead of storing every frequency.", "imi-seed-tables"),
    ("Unit record|unit records", "A framed piece of image data. Its kind says whether it carries DC, alpha, AC, exact blocks or a numeric stripe.", "imi-2-7-unit"),
    ("Plane plan|plane plans", "The transform or sampling layout selected for one color plane of an 8 × 8 parent block.", "v4-3-one"),
    ("Superblock|superblocks", "A larger transform made by merging adjacent 8 × 8 parent blocks.", "imi-2-9-superblocks"),
    ("Parent block|parent blocks", "An 8 × 8 block that may take part in a larger transform.", "imi-2-9-superblocks"),
    ("Channel map|channel maps", "The rule that translates a channel’s stored samples into coded values and back.", "imi-2-1-channel"),
    ("Gain map|gain maps", "A second image that adjusts the brightness of a base image for a different display range.", "imi-1-2-gain"),
    ("Near-lossless", "Numeric coding that allows a declared maximum reconstruction error in the sample domain.", "imi-2-6-near"),
    ("Image directory|front directory|tail directory", "The image index. Its entries locate framed objects and spatial tiles. A writer can store it at the front or the end, or omit it.", "v4-6-one"),
    ("Spatial tile|spatial tiles", "A rectangle whose groups sit together on disk. One range read can supply several workers.", "v4-5-1-spatial"),
    ("Group|groups", "A unit of decoding work. Once its setup, models and dependencies are available, a worker can decode its own entropy stream.", "v4-5-one"),
    ("Transform cell|transform cells", "A 16 × 16 region where the decoder resolves partition and transform settings.", "v4-3-one"),
    ("Stripe|stripes", "A band of sample rows coded together. A stripe splits work into lanes.", "imi-2-3-stripes"),
    ("Lane|lanes", "One of the parallel streams within a stripe.", "imi-2-3-stripes"),
    ("Slot|slots", "A position for a coded value after channel mapping. A constant channel can use no slot at all.", "imi-2-2-slots"),
    ("Model|models", "Tables and parameters that tell the entropy decoder how to interpret a stream of symbols.", "v4-4-one"),
    ("rANS", "Range asymmetric numeral systems. The decoder recovers one symbol at a time from an integer state and a frequency table.", "imi-3-entropy"),
    ("DC", "The constant component of a transform block. It carries the block’s overall level.", "v4-5-one"),
    ("AC", "The remaining transform coefficients. They describe how values vary within the block.", "v4-2-2-lossy"),
    ("DCT", "A discrete cosine transform expresses a block of samples as DC and AC coefficients.", "imi-2-8-lossy"),
    ("Quantizer|quantizers", "Sets the step size used to turn a transform coefficient into an integer code.", "imi-2-8-lossy"),
    ("Plane|planes", "A grid of samples with a role, such as alpha or luma. Different planes can have different resolutions.", "v4-planar-images"),
    ("Plane set|plane sets", "A collection of named planes and levels stored alongside a primary image.", "v4-1-1-plane"),
    ("View|views", "A named way to display an original, reduced image or preview backed by the primary image or a plane level.", "v4-1-2-native"),
    ("ROI", "Region of interest. A crop reader needs only the groups covering that region and their dependencies.", "v4-6-one"),
    ("Chunk|chunks", "A part of the outer image file identified by a four-byte tag, such as DATA.", "imi-1-1-chunks"),
    ("Record|records", "A numbered item with a length and a body. Where it occurs determines how to interpret the number.", "imi-0-primitives"),
    ("FourCC|FourCCs", "A four-byte identifier. Capitalization matters. For example, fRAM marks a frame.", "imi-1-1-chunks"),
    ("Varint|varints|uvarint|uvarints|LEB128|ULEB128", "An unsigned integer stored seven bits at a time, low bits first. The high bit says another byte follows. Use the shortest encoding.", "imi-0-primitives"),
    ("CICP", "Coding-independent code points identify color primaries, transfer characteristics, matrix coefficients and range.", "imi-1-0-header"),
    ("Digest|digests", "A value computed over specified bytes. The reader compares it with the stored value to check those bytes.", "imi-1-4-2-digest"),
    ("Byte pack|byte packs", "A record containing a method, decoded length and payload. Its enclosing format limits which methods are valid.", "pack-bounded"),
    ("Archive attachment|archive attachments", "A separately stored blob linked to an entry. The index records its key, length and digest.", "imi-binding-a-target"),
    ("Blob|blobs", "One sequence of bytes stored under a key in an archive. It can be a complete image.", "set-imij-set"),
    ("Segment|segments", "The entries, index and footer written together by one archive commit.", "set-appending"),
    ("Index page|index pages", "One independently addressable part of an archive index. A page can be a branch or a leaf.", "set-index-pages"),
    ("Branch|branches", "An index page that routes a lookup to a child using each child’s largest key.", "set-branch-child"),
    ("Leaf|leaves", "An index page that maps keys to blob offsets, lengths, digests and summaries.", "set-leaf-columns"),
]
fields = {
    "iCCP eXIf xMPp mDCv dWHI cLLI pRVW": "imi-1-1-chunks",
    "HEADER_RESOURCE_HINT": "v4-metadata-resource", "HEADER_PARAMETRIC_CICP parametric_cicp": "v4-parametric",
    "MODEL_DEFINITION": "v4-4-one", "TILE_BEGIN TILE_END": "v4-5-1-spatial",
    "UNIT_DC UNIT_ALPHA UNIT_AC UNIT_EXACT UNIT_STRIPE": "imi-2-7-unit",
    "BlobMetadata": "imi-metadata-and-attachments", "SSIMULACRA2": "imi-named-archive",
    "CBOR": "imi-smdt", "kVAL": "imi-image-attributes",
    "DATA": "imi-2-data", "uIDX": "v4-6-one", "pIDX sLOC": "imi-named-planes",
    "pIPG pREC": "v4-1-3-paged", "gMAP": "imi-1-2-gain", "cORg": "imi-1-1-1-historical",
    "aNIM fRAM": "imi-1-3-frames", "sDEF": "imi-sequence-defaults",
    "cSUM": "imi-1-4-file", "pSUM": "imi-1-4-1-decoded", "cALB": "imi-calb",
    "aXES": "imi-axes", "cORD": "imi-cord", "sMDT": "imi-smdt", "cATG": "imi-catg",
    "IMIJSEQ": "set-optional-sequence", "IMIJSET": "set-commit-footer",
    "mCMP": "v4-metadata-limits", "MinLZ": "pack-minlz",
    "misa77": "pack-misa77", "Zstd Zstandard": "pack-zstandard",
    "fast_lz Fast-LZ": "v4-12-3-shared", "zstd_groups": "v4-12-2-zstd",
    "Palette": "v4-palette-rows", "SubGreen": "v4-row-prediction", "M2": "v4-row-prediction",
    "adaptive_models AdaptiveModelTable": "v4-2-1-1-unified",
    "near_lossless": "imi-2-6-near", "H_ZSTD_DICT zstd_dict": "v4-12-2-1-shared",
    "exact_blocks": "imi-exact-blocks", "small_transforms": "imi-2-11-small",
    "scoped_checks": "v4-6-1-counted",
    "block_control dc_storage": "v4-2-2-lossy", "position_gap": "v4-3-one",
    "HEADER_PLANAR": "v4-planar-images", "metadata_pack": "pack-bounded",
}
targets = {}
aliases = {}
toc.append((1, "Glossary", "glossary"))
glossary = []
for names, description, rule in sorted(terms, key=lambda term: term[0].lower()):
    name, *others = names.split("|")
    anchor = "term-" + slugify(name)
    rule = destination(rule)
    glossary.append(f'<div id="{anchor}"><dt>{name}</dt><dd>{html.escape(description)} '
                    f'<a href="#{rule}">{html.escape(titles[rule])}</a></dd></div>')
    for word in [name, *others]:
        targets[word] = (anchor, description)
        if not word.isupper() and word != "rANS":
            targets[word.lower()] = targets[word.capitalize()] = (anchor, description)
    toc.append((3, name, anchor))
    aliases[anchor] = names
for words, rule in fields.items():
    anchor = destination(rule)
    aliases[anchor] = (aliases.get(anchor, "") + " " + words).strip()
    for word in words.split():
        targets[word] = (anchor, titles[anchor])
for anchor, title in titles.items():
    if anchor.startswith("v4-") and (number := re.match(r"(\d+(?:\.\d+)*)\.? ", title)):
        targets["section " + number[1]] = (anchor, title)

pattern = re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(w) for w in sorted(targets, key=len, reverse=True)) + r")(?![\w-])")


def link_terms(rendered, prefix=""):
    """Link the first mention per paragraph, list item, table row or field."""
    seen = set()
    section = None

    def link(match):
        word = match[0]
        anchor, description = targets[word]
        if word.startswith("section ") and prefix != "v4":
            return word
        if anchor == "term-slot" and (prefix == "set" or re.search(
                r"(?:digest|checksum|fixed|directory|front|byte|padding) $", match.string[:match.start()], re.I)):
            return word
        if anchor == "term-segment" and prefix != "set":
            return word
        if anchor == "term-group" and prefix == "set":
            return word
        if anchor in seen or anchor == section:
            return match[0]
        seen.add(anchor)
        return f'<a class="term" href="#{anchor}" title="{html.escape(description)}">{match[0]}</a>'

    parts = re.split(r'(<a\b[^>]*>.*?</a>|<pre\b[^>]*>.*?</pre>|<h[2-6]\b[^>]*>.*?</h[2-6]>|<[^>]+>)', rendered, flags=re.S)
    for i, part in enumerate(parts):
        if i % 2 == 0:
            parts[i] = pattern.sub(link, part)
        elif heading := re.match(r'<h[2-6] id="([^"]+)"', part):
            section = heading[1]
        elif re.match(r"<(?:p|li|tr|figcaption)\b|<span class=\"f-label\"", part):
            seen.clear()
    return "".join(parts)

V4_WIRE = '''
<section id="v4-overview" aria-label="IMI v1 wire overview">
  <h2>How an image is laid out</h2>
  <p>Read the <a href="#imi-1-0-header">header</a> to get the dimensions and
  <a href="#imi-0-1-features">required features</a>. Inside DATA, read the
  <a href="#v4-2-payload-setup">setup</a> before the first spatial tile.
  Each tile contains groups of work that can run in parallel.</p>
  <div class="wire-box b-file"><span class="wire-label">IMI v1 file</span>
    <div class="wire-row">
      <div class="wire-field b-sig"><span class="f-label">Signature + header length</span><span>89 49 4D 49 0D 0A 1A 0A</span></div>
      <div class="wire-field b-meta"><span class="f-label">Header: version 1</span><span>sample type, features, dimensions</span></div>
    </div>
    <div class="wire-box"><span class="wire-label">DATA</span>
      <div class="wire-field b-meta"><span class="f-label">Setup + directory placement</span><span>coding geometry, tile layout/order, defaults, banks, integrity policy</span></div>
      <div class="wire-box"><span class="wire-label">Tile in declared disk order</span>
        <div class="wire-row">
          <div class="wire-field b-feat"><span class="f-label">Begin</span><span>identity + optional exact-block plan</span></div>
          <div class="wire-field b-meta"><a class="f-label wire-link" href="#v4-4-one-model-definition-and-one-model-id-at-use">Typed model definitions</a><span>immutable IDs; payload or next-main lifetime</span></div>
          <div class="wire-field b-geom"><span class="f-label">DC / alpha / AC / exact groups</span><span>framed identity, resolved models and local entropy</span></div>
          <div class="wire-field b-feat"><span class="f-label">End</span><span>tile completion + optional digest</span></div>
        </div>
      </div>
      <p>Numeric images use the same tile framing with independent numeric groups.
      Each object can carry an XXH3-128 digest. Lossy numeric dependencies have
      explicit geometry; AC contexts do not depend on decoding an earlier group.</p>
    </div>
    <div class="wire-row">
      <div class="wire-field b-meta"><span class="f-label">Optional outer records</span><span>metadata, collections, encoded and bitmap checksums</span></div>
      <div class="wire-field b-feat"><span class="f-label">Tail directory, when declared</span><span>final chunk; a front directory is also supported</span></div>
    </div>
  </div>
  <p>For an indexed crop, use the <a href="#v4-6-one-index-schema-including-model-definitions">directory</a>
  to find the groups and models you need. A successful crop only checks part of
  the file. See <a href="#v4-6-1-counted-scoped-checks">what each check covers</a>.</p>
</section>
'''

toc_html = "\n".join(
    f'<a href="#{anchor}" data-terms="{html.escape(aliases.get(anchor, ""))}" class="level-{lvl}">{html.escape(title)}</a>'
    for lvl, title, anchor in toc
)

WIRE_EXAMPLES_HTML = r"""
<section id="quick-ref" class="wire-atlas">

  <div class="proof-banner">
    <span class="proof-badge">WIRE CHECKS</span>
    <div>
      <strong>Selected wire rules checked against the implementation</strong>
      <p>The registry and wire tests check assigned IDs, signature, and header fields. These checks are not a proof of the entire specification. <a href="../imi/validation.html">Strict IMI v1 validation</a> fully decodes every recognized image and verifies every declared checksum; missing checksums remain absent.</p>
    </div>
  </div>

  <h3 id="diag-examples">Wire Examples by Image Type</h3>
  <p class="atlas-note">Each example shows the exact bytes on the wire for common configurations. The <code>present</code> mask controls which <a href="#imi-1-0-header">header fields</a> appear; most fields take their defaults at zero cost.</p>

  <div class="examples-grid">
    <div class="example-card">
      <div class="ex-title">
        <span class="ex-tag ex-lossless">Lossless</span>
        <strong>RGB u8</strong>
        <span class="ex-subtitle">Simplest &mdash; 4-byte header</span>
      </div>
      <div class="ex-wire">
        <div class="wire-box b-mini">
          <div class="wire-row">
            <div class="wire-field b-sig"><span class="f-label">sig</span><span class="f-size">8B</span></div>
            <div class="wire-field b-len"><span class="f-label">hdr_len</span></div>
            <div class="wire-field b-meta"><span class="f-label">ver=1</span></div>
            <div class="wire-field b-feat"><span class="f-label">present=0</span></div>
            <div class="wire-field b-geom"><span class="f-label">W</span></div>
            <div class="wire-field b-geom"><span class="f-label">H</span></div>
            <div class="wire-field b-data" style="flex:1"><span class="f-label">DATA: IMI v1 lossless rANS groups</span></div>
          </div>
        </div>
      </div>
      <div class="ex-hex"><code>89 49 4D 49 0D 0A 1A 0A <em>04</em> 01 00 <em>W H</em> &middot; DATA ...</code></div>
      <p class="ex-note">present=0x00: all defaults (version=1, coding=lossless, sample=u8, channels=RGB, cicp=sRGB).</p>
    </div>

    <div class="example-card">
      <div class="ex-title">
        <span class="ex-tag ex-lossless">Fast-LZ</span>
        <strong>RGB u8 Fast / Fastest</strong>
        <span class="ex-subtitle">Shared filters with misa77 or MinLZ</span>
      </div>
      <div class="ex-wire">
        <div class="wire-box b-mini">
          <div class="wire-row">
            <div class="wire-field b-sig"><span class="f-label">sig</span></div>
            <div class="wire-field b-len"><span class="f-label">hdr_len</span></div>
            <div class="wire-field b-meta"><span class="f-label">ver=1</span></div>
            <div class="wire-field b-feat"><span class="f-label">features</span><span class="f-size">fast_lz (19)</span></div>
            <div class="wire-field b-geom"><span class="f-label">W H</span></div>
            <div class="wire-field b-data" style="flex:1"><span class="f-label">DATA: filter + misa77/MinLZ</span></div>
          </div>
        </div>
      </div>
      <p class="ex-note">For packed SubGreen rows with filter 14, <code>0x73</code> selects MinLZ and <code>0x74</code> selects misa77.</p>
    </div>

    <div class="example-card">
      <div class="ex-title">
        <span class="ex-tag ex-lossless">Hybrid</span>
        <strong>RGB u8 Compact (e10)</strong>
        <span class="ex-subtitle">rANS ClusteredRes + Zstd groups</span>
      </div>
      <div class="ex-wire">
        <div class="wire-box b-mini">
          <div class="wire-row">
            <div class="wire-field b-sig"><span class="f-label">sig</span></div>
            <div class="wire-field b-len"><span class="f-label">hdr_len</span></div>
            <div class="wire-field b-meta"><span class="f-label">ver=1</span></div>
            <div class="wire-field b-feat"><span class="f-label">features</span><span class="f-size">16+17+18</span></div>
            <div class="wire-field b-geom"><span class="f-label">W H</span></div>
            <div class="wire-field b-data" style="flex:1"><span class="f-label">DATA: rANS + Zstd</span></div>
          </div>
        </div>
      </div>
      <p class="ex-note">A zero selector starts an rANS stripe. Selector <code>0x72</code> uses the same packed SubGreen rows as <code>0x73</code> with a Zstd frame.</p>
    </div>

    <div class="example-card">
      <div class="ex-title">
        <span class="ex-tag ex-lossless">Lossless</span>
        <strong>RGBA u16</strong>
        <span class="ex-subtitle">6 header bytes</span>
      </div>
      <div class="ex-wire">
        <div class="wire-box b-mini">
          <div class="wire-row">
            <div class="wire-field b-sig"><span class="f-label">sig</span><span class="f-size">8B</span></div>
            <div class="wire-field b-len"><span class="f-label">hdr_len</span></div>
            <div class="wire-field b-meta"><span class="f-label">ver=1</span></div>
            <div class="wire-field b-feat"><span class="f-label">present=0x0A</span></div>
            <div class="wire-field b-pix"><span class="f-label">sample=1</span><span class="f-size">u16</span></div>
            <div class="wire-field b-pix"><span class="f-label">chan=4</span><span class="f-size">RGBA</span></div>
            <div class="wire-field b-geom"><span class="f-label">W</span></div>
            <div class="wire-field b-geom"><span class="f-label">H</span></div>
            <div class="wire-field b-data" style="flex:1"><span class="f-label">DATA</span></div>
          </div>
        </div>
      </div>
      <p class="ex-note">present bits 1+3 set (sample, channels differ from defaults).</p>
    </div>

    <div class="example-card">
      <div class="ex-title">
        <span class="ex-tag ex-lossy">Lossy</span>
        <strong>RGB u8 QYbr</strong>
        <span class="ex-subtitle">Lossy with nested DC</span>
      </div>
      <div class="ex-wire">
        <div class="wire-box b-mini">
          <div class="wire-row">
            <div class="wire-field b-sig"><span class="f-label">sig</span></div>
            <div class="wire-field b-len"><span class="f-label">hdr_len</span></div>
            <div class="wire-field b-meta"><span class="f-label">ver=1</span></div>
            <div class="wire-field b-feat"><span class="f-label">present=0x01</span></div>
            <div class="wire-field b-cod"><span class="f-label">coding=2</span><span class="f-size">QYbr</span></div>
            <div class="wire-field b-geom"><span class="f-label">W H</span></div>
            <div class="wire-field b-data" style="flex:1"><span class="f-label">DATA: <a href="#imi-2-8-lossy-quantization-and-matrices-0-and-1" class="wire-link" style="color:#bbf7d0">lossy setup</a> + DC/AC units</span></div>
          </div>
        </div>
      </div>
      <p class="ex-note">present bit 0 only (coding=QYbr). <code>lossy</code> feature (bit 9) is implied by coding, not in mask.</p>
    </div>

    <div class="example-card">
      <div class="ex-title">
        <span class="ex-tag ex-lossless">Lossless</span>
        <strong>F32 Gray HDR</strong>
        <span class="ex-subtitle">Scientific float + CICP PQ</span>
      </div>
      <div class="ex-wire">
        <div class="wire-box b-mini">
          <div class="wire-row">
            <div class="wire-field b-sig"><span class="f-label">sig</span></div>
            <div class="wire-field b-len"><span class="f-label">hdr_len</span></div>
            <div class="wire-field b-meta"><span class="f-label">ver=1</span></div>
            <div class="wire-field b-feat"><span class="f-label">present=0x4A</span></div>
            <div class="wire-field b-pix"><span class="f-label">sample=5</span><span class="f-size">f32</span></div>
            <div class="wire-field b-pix"><span class="f-label">chan=1</span><span class="f-size">Gray</span></div>
            <div class="wire-field b-col"><span class="f-label">cicp</span><span class="f-size">9,16,0,1</span></div>
            <div class="wire-field b-geom"><span class="f-label">W H</span></div>
            <div class="wire-field b-data" style="flex:1"><span class="f-label">DATA</span></div>
          </div>
        </div>
      </div>
      <p class="ex-note">present bits 1+3+6 (sample=f32, channels=Gray, cicp=PQ). <code>samples_32</code> (bit 8) implied by f32.</p>
    </div>

    <div class="example-card">
      <div class="ex-title">
        <span class="ex-tag ex-ext">Extended</span>
        <strong>Oklab f16</strong>
        <span class="ex-subtitle">Perceptual color space</span>
      </div>
      <div class="ex-wire">
        <div class="wire-box b-mini">
          <div class="wire-row">
            <div class="wire-field b-sig"><span class="f-label">sig</span></div>
            <div class="wire-field b-len"><span class="f-label">hdr_len</span></div>
            <div class="wire-field b-meta"><span class="f-label">ver=1</span></div>
            <div class="wire-field b-feat"><span class="f-label">present=0x0E</span></div>
            <div class="wire-field b-feat"><span class="f-label">features</span><span class="f-size">pixel_models</span></div>
            <div class="wire-field b-pix"><span class="f-label">sample=2</span><span class="f-size">f16</span></div>
            <div class="wire-field b-pix"><span class="f-label">chan=6</span><span class="f-size">Oklab</span></div>
            <div class="wire-field b-geom"><span class="f-label">W H</span></div>
            <div class="wire-field b-data" style="flex:1"><span class="f-label">DATA</span></div>
          </div>
        </div>
      </div>
      <p class="ex-note">Channels 5-10 require feature <code>pixel_models</code> (bit 12) in the <a href="#imi-0-1-features">feature mask</a>.</p>
    </div>

    <div class="example-card">
      <div class="ex-title">
        <span class="ex-tag ex-ext">Extended</span>
        <strong>i64 signed wide</strong>
        <span class="ex-subtitle">64-bit integer detector data</span>
      </div>
      <div class="ex-wire">
        <div class="wire-box b-mini">
          <div class="wire-row">
            <div class="wire-field b-sig"><span class="f-label">sig</span></div>
            <div class="wire-field b-len"><span class="f-label">hdr_len</span></div>
            <div class="wire-field b-meta"><span class="f-label">ver=1</span></div>
            <div class="wire-field b-feat"><span class="f-label">present=0x06</span></div>
            <div class="wire-field b-feat"><span class="f-label">features</span><span class="f-size">wide_samples</span></div>
            <div class="wire-field b-pix"><span class="f-label">sample=9</span><span class="f-size">i64</span></div>
            <div class="wire-field b-geom"><span class="f-label">W H</span></div>
            <div class="wire-field b-data" style="flex:1"><span class="f-label">DATA</span></div>
          </div>
        </div>
      </div>
      <p class="ex-note">64-bit samples coded as two 32-bit words (<a href="#imi-2-1-channel-maps">§2.1</a>). <code>wide_samples</code> (bit 3) + implied <code>samples_32</code> (bit 8).</p>
    </div>
  </div>

</section>
"""

chapters = [
    f'<article data-source="{path}">{link_terms(rendered[path], prefix)}</article>'
    for path, prefix in documents.items()
]
chapters.extend([
    f'<article>{link_terms(V4_WIRE)}</article>',
    f'<article id="shared-spec">{link_terms(WIRE_EXAMPLES_HTML)}</article>',
    f'<article><h2 id="glossary">Glossary</h2><dl class="glossary">{"".join(glossary)}</dl></article>',
])

page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>IMI &amp; IMIJ-Set Wire Specification</title>
  <link rel="canonical" href="{page_origin}/spec/">
  <script src="../imi/site-origin.js"></script>
  <link rel="stylesheet" href="./style.css">
  <style>
    /* ─── Wire Diagram Styles (inline, not in style.css) ─── */
    .wire-atlas {{
      margin: 24px 0 48px;
    }}
    .wire-atlas h3 {{
      font: 700 20px/1.3 var(--sans);
      color: var(--ink);
      margin: 48px 0 8px;
      padding-bottom: 8px;
      border-bottom: 2px solid var(--line);
    }}
    .wire-atlas h3:first-of-type {{ margin-top: 24px; }}
    .wire-atlas h4 {{
      font: 600 16px/1.3 var(--sans);
      color: var(--ink);
      margin: 20px 0 8px;
    }}
    .atlas-note {{
      font: 400 14.5px/1.65 var(--sans);
      color: var(--muted);
      margin: 0 0 16px;
    }}


    .table-wrap {{ overflow-x: auto; }}
    .spec-svg-diagram {{
      margin: 16px 0 22px;
      padding: 10px;
      background: #0d1320;
      border: 1px solid var(--line);
      border-radius: 10px;
      max-width: 100%;
      overflow-x: auto;
    }}
    .spec-svg-diagram svg {{
      max-width: 100%;
      height: auto;
      display: block;
      margin: 0 auto;
    }}
    .spec-svg-diagram figcaption {{
      margin-top: 8px;
      font: 500 12.5px/1.4 var(--sans);
      color: var(--muted);
      text-align: center;
    }}

    /* ─── Proof Banner ─── */
    .proof-banner {{
      display: flex;
      gap: 16px;
      align-items: center;
      padding: 14px 18px;
      background: linear-gradient(135deg, #1a2e1a 0%, #1a2518 100%);
      border: 1px solid #3d6b3d;
      border-radius: 10px;
      margin-bottom: 28px;
    }}
    .proof-banner p {{ margin: 4px 0 0; font: 400 13px/1.5 var(--sans); color: var(--muted); }}
    .proof-badge {{
      font: 700 11px var(--mono);
      background: #4ade80;
      color: #0a1f0a;
      padding: 6px 12px;
      border-radius: 6px;
      letter-spacing: 1px;
      flex: none;
      white-space: nowrap;
    }}

    /* ─── Nested Box Diagrams ─── */
    .wire-box {{
      border: 2px solid var(--line);
      border-radius: 8px;
      padding: 4px;
      background: var(--bg);
      position: relative;
      max-width: 100%;
      overflow-x: auto;
    }}
    .wire-label {{
      font: 700 11px/1 var(--mono);
      letter-spacing: 0.5px;
      padding: 3px 8px;
      border-radius: 4px;
      margin: 2px 2px 4px;
      display: inline-block;
      color: #fff;
      background: #374151;
    }}
    a.wire-link {{
      text-decoration: none;
      cursor: pointer;
    }}
    a.wire-link:hover {{
      text-decoration: underline;
    }}
    .wire-row {{
      display: flex;
      gap: 4px;
      padding: 2px;
      align-items: stretch;
    }}
    .wire-layout {{ margin: 12px 0 18px; }}
    .wire-layout .wire-row {{ flex-wrap: wrap; }}
    .wire-layout .wire-field {{ flex: 1 1 110px; min-width: 0; }}
    .wire-layout .f-label, .wire-layout .f-size {{
      white-space: normal;
      overflow-wrap: anywhere;
    }}
    .wire-field {{
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 1px;
      padding: 6px 8px;
      border-radius: 5px;
      border: 1.5px solid;
      min-width: 40px;
      text-align: center;
      transition: transform 0.1s, box-shadow 0.1s;
    }}
    .wire-field:hover {{
      transform: translateY(-1px);
      box-shadow: 0 3px 12px #0006;
    }}
    .f-label {{
      font: 600 11.5px/1.2 var(--mono);
      color: var(--ink);
      white-space: nowrap;
    }}
    .f-size {{
      font: 400 10px/1.1 var(--mono);
      color: var(--muted);
      white-space: nowrap;
    }}
    .f-val {{
      font: 700 10px/1.1 var(--mono);
      white-space: nowrap;
    }}
    .f-hex {{
      font: 400 9.5px/1.1 var(--mono);
      white-space: nowrap;
    }}

    /* ─── Color Palette (vibrant, distinct) ─── */
    .b-file {{ border-color: #64748b; background: #0f172a; }}
    .b-file > .wire-label {{ background: #475569; }}

    .b-sig {{ background: #312e81; border-color: #6366f1; color: #c7d2fe; }}
    .b-sig .f-label {{ color: #e0e7ff; }}
    .b-sig .f-hex {{ color: #a5b4fc; }}

    .b-len {{ background: #1e1b4b; border-color: #818cf8; }}
    .b-len .f-label {{ color: #c7d2fe; }}

    .b-hdr {{ border-color: #0ea5e9; background: #0c1929; }}
    .b-hdr > .wire-label {{ background: #0284c7; }}

    .b-meta {{ background: #1a2332; border-color: #38bdf8; }}
    .b-meta .f-label {{ color: #bae6fd; }}
    .b-meta .f-val {{ color: #7dd3fc; }}

    .b-feat {{ background: #2a1a0a; border-color: #f59e0b; }}
    .b-feat .f-label {{ color: #fde68a; }}
    .b-feat .f-size {{ color: #d4a04a; }}

    .b-geom {{ background: #0a2a1a; border-color: #34d399; }}
    .b-geom .f-label {{ color: #a7f3d0; }}

    .b-rec {{ background: #1a0a2a; border-color: #a78bfa; }}
    .b-rec .f-label {{ color: #ddd6fe; }}
    .b-rec .f-size {{ color: #a78bfa; }}

    .b-chunk {{ border-color: #64748b; background: #111827; }}
    .b-chunk > .wire-label {{ background: #4b5563; }}

    .b-data {{ background: #0a2818; border-color: #22c55e; }}
    .b-data .f-label {{ color: #bbf7d0; }}
    .b-data .f-size {{ color: #6ee7b7; }}

    .b-pix {{ background: #1a0a2a; border-color: #c084fc; }}
    .b-pix .f-label {{ color: #e9d5ff; }}
    .b-pix .f-size {{ color: #c084fc; }}

    .b-col {{ background: #0a1a30; border-color: #60a5fa; }}
    .b-col .f-label {{ color: #bfdbfe; }}
    .b-col .f-size {{ color: #93c5fd; }}

    .b-cod {{ background: #2a1a00; border-color: #eab308; }}
    .b-cod .f-label {{ color: #fef08a; }}
    .b-cod .f-size {{ color: #d4a04a; }}

    /* Payload specific */
    .b-data-outer {{ border-color: #22c55e; background: #071a0e; }}
    .b-data-outer > .wire-label {{ background: #16a34a; }}
    .b-lossy-outer {{ border-color: #f97316; background: #1a0f05; }}
    .b-lossy-outer > .wire-label {{ background: #ea580c; }}

    .b-head {{ border-color: #6366f1; background: #0f0f2a; }}
    .b-head > .wire-label {{ background: #4f46e5; }}

    .b-stripe {{ border-color: #06b6d4; background: #071a20; }}
    .b-stripe > .wire-label {{ background: #0891b2; }}
    .b-stripe-etc {{ background: #111; border-color: #444; display:flex; align-items:center; padding: 8px; }}

    .b-pred {{ background: #1a1a30; border-color: #818cf8; }}
    .b-pred .f-label {{ color: #c7d2fe; }}
    .b-pred .f-size {{ color: #a5b4fc; }}

    .b-rans {{ background: #1a0020; border-color: #e879f9; }}
    .b-rans .f-label {{ color: #f5d0fe; }}
    .b-rans .f-size {{ color: #d946ef; }}

    .b-rans-detail {{ margin-top: 8px; }}
    .b-rans-lane {{ background: #2a0030; border-color: #e879f9; }}
    .b-rans-lane .f-label {{ color: #f0abfc; font-size: 10px; }}
    .b-rans-lane-etc {{ background: #1a0020; border-color: #444; display:flex; align-items:center; }}

    .b-dc-nest {{ border-color: #3b82f6; background: #0a1530; }}
    .b-dc-nest > .wire-label {{ background: #2563eb; }}
    .b-ac {{ border-color: #f59e0b; background: #1a1505; }}
    .b-ac > .wire-label {{ background: #d97706; }}
    .b-alpha-nest {{ border-color: #a78bfa; background: #150a2a; }}
    .b-alpha-nest > .wire-label {{ background: #7c3aed; }}
    .b-exact-nest {{ border-color: #f43f5e; background: #1a0a0a; }}
    .b-exact-nest > .wire-label {{ background: #e11d48; }}

    .b-rec-box {{ border-color: #a78bfa; background: #0f0a20; }}
    .b-rec-box > .wire-label {{ background: #7c3aed; }}

    .b-archive {{ border-color: #8b5cf6; background: #0f0a20; }}
    .b-archive > .wire-label {{ background: #7c3aed; }}
    .b-btree {{ border-color: #a78bfa; background: #150f30; }}
    .b-btree > .wire-label {{ background: #6d28d9; }}
    .b-commit {{ background: #2a0a30; border-color: #d946ef; }}
    .b-commit .f-label {{ color: #f5d0fe; }}
    .b-commit .f-size {{ color: #e879f9; }}
    .b-commit .f-val {{ color: #d946ef; font-weight: 400; }}

    .b-morton {{ border-color: #6366f1; background: #0f0f2a; }}
    .b-morton > .wire-label {{ background: #4f46e5; }}

    .b-mini {{ border: 1.5px solid #334155; background: #0f172a; padding: 2px; }}
    .b-mini .wire-row {{ gap: 3px; }}
    .b-mini .wire-field {{ padding: 4px 6px; }}

    /* ─── Detail box ─── */
    .detail-box {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 16px 20px;
      margin: 16px 0 24px;
    }}
    .detail-box h4 {{ margin: 0 0 6px; }}
    .detail-box p {{ font: 400 14px/1.65 var(--sans); color: var(--muted); margin: 0 0 12px; }}

    /* ─── Grammar cards ─── */
    .grammar-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 16px;
      margin: 16px 0 24px;
    }}
    .grammar-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 16px;
    }}
    .grammar-card h4 {{ margin: 0 0 10px; font-size: 15px; }}
    .tag-case {{
      margin-top: 10px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .tc {{ font: 400 12.5px/1.4 var(--sans); color: var(--muted); }}
    .tc-crit {{ color: #fbbf24; font-weight: 600; }}
    .tc-anc {{ color: #86efac; font-weight: 600; }}

    /* ─── Chunk catalog ─── */
    .chunk-catalog {{
      margin: 16px 0 24px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 16px;
    }}
    .chunk-catalog h4 {{ margin: 0 0 12px; font-size: 15px; }}
    .cc-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
      gap: 6px;
    }}
    .cc-item {{
      display: flex;
      align-items: baseline;
      gap: 8px;
      padding: 5px 8px;
      border-radius: 5px;
      font: 400 13px/1.4 var(--sans);
      color: var(--muted);
    }}
    .cc-item a {{ color: inherit; }}
    .cc-item a:hover {{ color: var(--accent); }}
    .cc-item code {{
      font: 700 12px var(--mono);
      flex: none;
    }}
    .cc-crit {{ background: #fbbf2410; }}
    .cc-crit code {{ color: #fbbf24; }}
    .cc-anc {{ background: #86efac10; }}
    .cc-anc code {{ color: #86efac; }}

    /* ─── Field table ─── */
    .field-table {{
      margin: 16px 0 28px;
      border: 1px solid var(--line);
      border-radius: 10px;
      overflow-x: auto;
      max-width: 100%;
      background: var(--panel);
    }}
    .ft-row {{
      display: grid;
      grid-template-columns: 48px 120px 72px 72px 1fr;
      gap: 0;
      padding: 0;
      border-bottom: 1px solid var(--line);
      font: 400 13.5px/1.5 var(--sans);
      align-items: center;
    }}
    .ft-row:last-child {{ border-bottom: none; }}
    .ft-header {{
      background: var(--panel-alt);
      font-weight: 700;
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: var(--muted);
    }}
    .ft-row > span {{
      padding: 8px 10px;
    }}
    .ft-bit {{ font: 600 13px var(--mono); color: var(--accent); text-align: center; }}
    .ft-name {{ font-family: var(--mono); font-weight: 600; color: var(--ink); }}
    .ft-type {{ font: 400 12px var(--mono); color: var(--muted); }}
    .ft-default {{ font: 400 12px var(--mono); color: var(--muted); }}
    .ft-desc {{ color: var(--muted); font-size: 13px; }}
    .ft-desc a {{ color: var(--muted); }}
    .ft-desc a:hover {{ color: var(--accent); }}
    .ft-desc strong {{ color: var(--ink); }}

    .b-feat-row {{ background: #f59e0b08; }}
    .b-cod-row {{ background: #eab30808; }}
    .b-pix-row {{ background: #c084fc08; }}
    .b-col-row {{ background: #60a5fa08; }}

    /* Sample & channel type badges */
    .st-baseline, .st-signed, .st-ext, .st-wide,
    .ch-base, .ch-ext {{
      display: inline-block;
      padding: 1px 6px;
      border-radius: 3px;
      font: 600 11.5px/1.4 var(--mono);
      margin: 1px 2px;
    }}
    .st-baseline {{ background: #22c55e20; color: #86efac; border: 1px solid #22c55e44; }}
    .st-signed {{ background: #f59e0b18; color: #fde68a; border: 1px solid #f59e0b44; }}
    .st-ext {{ background: #3b82f618; color: #93c5fd; border: 1px solid #3b82f644; }}
    .st-wide {{ background: #e879f918; color: #f5d0fe; border: 1px solid #e879f944; }}
    .ch-base {{ background: #22c55e20; color: #86efac; border: 1px solid #22c55e44; }}
    .ch-ext {{ background: #e879f918; color: #f5d0fe; border: 1px solid #e879f944; }}

    .st-baseline sup, .st-signed sup, .st-ext sup, .st-wide sup,
    .ch-base sup, .ch-ext sup {{
      font-size: 9px;
      opacity: 0.7;
      margin-left: 1px;
    }}

    /* ─── Wire Examples ─── */
    .examples-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(440px, 1fr));
      gap: 16px;
      margin: 16px 0 24px;
    }}
    .example-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .ex-title {{
      display: flex;
      align-items: baseline;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .ex-title strong {{
      font: 700 16px var(--sans);
      color: var(--ink);
    }}
    .ex-subtitle {{
      font: 400 13px var(--sans);
      color: var(--muted);
    }}
    .ex-tag {{
      font: 700 10px var(--mono);
      padding: 3px 8px;
      border-radius: 4px;
      letter-spacing: 0.5px;
      text-transform: uppercase;
      flex: none;
    }}
    .ex-lossless {{ background: #22c55e20; color: #4ade80; border: 1px solid #22c55e55; }}
    .ex-lossy {{ background: #f9731620; color: #fb923c; border: 1px solid #f9731655; }}
    .ex-ext {{ background: #8b5cf620; color: #a78bfa; border: 1px solid #8b5cf655; }}
    .ex-wire {{ overflow-x: auto; }}
    .ex-hex {{
      font: 400 12px/1.4 var(--mono);
      color: var(--muted);
      padding: 6px 10px;
      background: var(--bg);
      border-radius: 5px;
      border: 1px solid var(--line);
      overflow-x: auto;
      white-space: nowrap;
    }}
    .ex-hex em {{ color: var(--accent); font-style: normal; font-weight: 600; }}
    .ex-note {{
      font: 400 12.5px/1.5 var(--sans);
      color: var(--muted);
      margin: 0;
    }}
    .ex-note a {{ color: var(--muted); }}
    .ex-note a:hover {{ color: var(--accent); }}

    @media (max-width: 860px) {{
      .spec-layout {{ grid-template-columns: minmax(0, 1fr); }}
      .spec-toc {{ position: static; max-height: 240px; }}
      .proof-banner {{ flex-wrap: wrap; }}
      .wire-row {{ flex-wrap: wrap; }}
      .examples-grid {{ grid-template-columns: minmax(0, 1fr); }}
      .grammar-grid {{ grid-template-columns: minmax(0, 1fr); }}
      .ft-row {{ grid-template-columns: 2.6em 1.4fr 1fr 1fr; }}
      .ft-row > span {{ padding: .55em .4em; }}
      .ft-row .ft-desc {{ grid-column: 2 / -1; padding-top: 0; font-size: 14px; }}
      .ft-header > :last-child {{ display: none; }}
      .cc-grid {{ grid-template-columns: minmax(0, 1fr); }}
      .spec-body {{ overflow-wrap: anywhere; }}
    }}
    .spec-body article > :first-child {{ margin-top: 0; }}
    .spec-toc a[hidden] {{ display: none; }}
    .spec-toc a[aria-current] {{ background: var(--panel-alt); color: white; }}
    @media print {{
      .spec-body article[hidden] {{ display: block; }}
      .spec-layout {{ display: block; }}
      .spec-toc, .paths, .find-term, .topbar {{ display: none !important; }}
      article + article {{ break-before: page; }}
      .spec-body pre {{ white-space: pre-wrap; }}
    }}
    .find-term {{ display: none; }}
    .topbar {{ position: static; }}
    .spec-toc {{ top: 1rem; max-height: calc(100dvh - 2rem); padding: 0 12px 12px; }}
    .spec-toc input {{ position: sticky; top: 0; scroll-margin-top: 12px; font: 16px var(--sans); padding: .65em; margin: 0 0 .5em; }}
    .spec-toc a {{ font: 14px/1.4 var(--sans); white-space: normal; overflow-wrap: anywhere; padding: 6px; }}
    .spec-toc .level-1 {{ color: var(--accent); font-weight: 700; margin-top: .7em; }}
    .spec-toc .level-2 {{ color: var(--ink); font-weight: 600; }}
    .spec-toc :is(.level-3,.level-4,.level-5) {{ padding-left: 1rem; }}
    .spec-body {{ min-width: 0; font: 16px/1.68 var(--sans); overflow-wrap: anywhere; }}
    .spec-body :is(h2,h3,h4,h5,h6) {{ line-height: 1.3; text-wrap: balance; margin: 2em 0 .7em; }}
    .spec-body h2 {{ font-size: 1.75rem; }}
    .spec-body h3 {{ font-size: 1.48rem; }}
    .spec-body h4 {{ font-size: 1.25rem; }}
    .spec-body h5, .spec-body h6 {{ font-size: 1.1rem; }}
    .spec-body [id] {{ scroll-margin-top: 1.5rem; }}
    .spec-body :target {{ box-shadow: -4px 0 var(--accent); padding-left: .7rem; }}
    .spec-body :is(p,ul,ol) {{ max-width: 72ch; margin: .95em 0; }}
    .spec-body :is(ul,ol) {{ padding-left: 1.6em; }}
    .spec-body li {{ margin: .65em 0; padding-left: .28em; }}
    .spec-body li :is(p,ul,ol) {{ margin: .4em 0; }}
    .spec-body li::marker {{ color: var(--accent); font-weight: 600; }}
    .spec-body table {{ font: 15px/1.55 var(--sans); overflow-wrap: normal; }}
    .spec-body :is(td,th) {{ vertical-align: top; padding: .78em .9em; }}
    .spec-body tbody tr:nth-child(even) {{ background: var(--panel-alt); }}
    .spec-body code {{ font-size: .9em; }}
    .spec-body :is(p,li,td,dd) code {{ background: #94c3a014; border-radius: .2em; padding: .1em .22em; }}
    .spec-body pre {{ font: 15px/1.6 var(--mono); border-left: 3px solid #547360; }}
    .spec-body pre code {{ font-size: inherit; }}
    .syn-comment {{ color: #aec0b7; font-style: italic; }}
    .syn-string, .syn-number {{ color: var(--warm); }}
    .syn-type {{ color: var(--blue); }}
    .syn-keyword {{ color: #e6b3ff; font-weight: bold; }}
    .syn-op {{ color: #84e1cb; }}
    .spec-body a, .paths a {{ text-decoration: underline; text-underline-offset: .19em; }}
    .spec-body a.term {{ color: #b4d8ef; text-decoration-color: #8fcaff80; }}
    .spec-body :is(.wire-box,.wire-layout) a.term {{ color: inherit; text-decoration-color: currentColor; }}
    .spec-body a:hover, .paths a:hover {{ color: white; text-decoration-thickness: 2px; }}
    .spec-body .permalink {{ font: .8em var(--mono); text-decoration: none; color: var(--muted); }}
    .paths {{ display: flex; flex-wrap: wrap; gap: .6em 1.5em; font-weight: 600; }}
    .glossary {{ max-width: 72ch; }}
    .glossary div {{ border-top: 1px solid var(--line); padding: 1em 0; }}
    .glossary dt {{ font-weight: bold; color: var(--blue); }}
    .glossary dd {{ margin: .25em 0 0; }}
    .glossary dd a {{ display: block; margin-top: .2em; }}
    #v4-overview h2 {{ margin-top: 0; }}
    .wire-box :is(.f-label,.f-size,.f-val,.f-hex) {{ white-space: normal; overflow-wrap: anywhere; line-height: 1.4; }}
    .wire-box .f-label {{ font-size: 13px; }}
    .wire-box .f-size {{ font-size: 12px; }}
    .wire-row {{ flex-wrap: wrap; }}
    @media (max-width: 860px) {{
      .spec-toc {{ max-height: 190px; }}
      .find-term {{
        display: block; position: fixed; bottom: 12px; right: 12px; z-index: 3;
        padding: .55em 1em; border: 1px solid var(--line); border-radius: 2em;
        background: var(--panel-alt); box-shadow: 0 3px 15px #0007;
      }}
      .topbar {{ gap: 6px; }}
      .nav {{ flex-wrap: nowrap; width: 100%; overflow-x: auto; white-space: nowrap; }}
      .container {{ padding-top: 8px; }}
      .hero {{ padding: 18px 0; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <a class="brand" href="../imi/index.html"><span class="mark">i</span> IMI <span>FORMAT</span> <small>IMI v1 · archive v2</small></a>
    <nav class="nav" aria-label="IMI site navigation">
      <a href="../imi/index.html">IMI Home</a>
      <a href="../imi/why.html">Why IMI?</a>
      <a href="../imi/encode.html">Encoder Lab</a>
      <a href="../imi/benchmarks.html">Benchmarks</a>
      <a href="../imi/qybr.html">QYbr Paper &amp; Eval</a>
      <a href="../gigapixel/">Gigapixel Explorer</a>
      <a href="../codestream-atlas/">3D Codestream Atlas</a>
      <a href="#reader" aria-current="page">Format Spec</a>
    </nav>
  </header>

  <main id="reader" class="container">
    <section class="hero">
      <p class="eyebrow">Format reference · IMI v1 · IMIJ-set v2</p>
      <h1>IMI images and archives</h1>
      <p class="lede">An <strong>.imi</strong> image starts with a header.
        An <strong>.imijset</strong> archive stores many files and puts its index location at the end.
        Follow a linked term for a definition or the exact field layout.</p>
      <nav class="paths" aria-label="Start reading">
        <a href="#guide-reading-imi-images-and-archives">Guide</a>
        <a href="#v4-overview">Image layout</a>
        <a href="#set-imij-set-version-3-tamper-evident-versioned-archive">Find an archive entry</a>
        <a href="#diag-examples">See example bytes</a>
        <a href="#imi-metadata-and-attachments">Blob metadata</a>
        <a href="#glossary">Glossary</a>
        <a id="view-mode" href="?view=all">Complete reference</a>
      </nav>
    </section>

    <div class="spec-layout" style="margin-top:24px">
      <aside class="spec-toc" aria-label="Specification table of contents">
        <input id="toc-filter" type="search" placeholder="Find a term or section…" aria-label="Find a term or section">
        <div id="toc-links">{toc_html}</div>
      </aside>
      <div class="spec-body">
        {"".join(chapters)}
      </div>
    </div>
    <a class="find-term" href="#toc-filter">Find a term ↑</a>
  </main>
  <script>
    const input = document.getElementById('toc-filter');
    document.querySelector('.find-term').addEventListener('click', () => input.select());
    const links = [...document.querySelectorAll('#toc-links a')];
    const chapters = [...document.querySelectorAll('.spec-body > article')];
    const target = hash => document.getElementById(
      hash === '#imi-imi-format-shared-container-primitives-and-arithmetic-reference'
        ? 'imi-image-header-and-chunks' : hash.slice(1));
    const chapterOf = hash => target(hash)?.closest('article');
    const full = new URLSearchParams(location.search).get('view') === 'all';
    const mode = document.getElementById('view-mode');
    let current = chapters[0];
    function filter() {{
      const q = input.value.trim().toLowerCase();
      for (const a of links) {{
        const here = chapterOf(a.hash) === current;
        const title = a.classList.contains('level-1');
        a.hidden = q ? !(a.textContent + ' ' + a.dataset.terms).toLowerCase().includes(q)
                     : !(full || title || here);
        if ((title && here) || location.hash === a.hash) a.setAttribute('aria-current', 'location');
        else a.removeAttribute('aria-current');
      }}
    }}
    function showChapter() {{
      if (location.hash === '#toc-filter') return;
      current = chapterOf(location.hash) || chapters[0];
      for (const chapter of chapters) chapter.hidden = !full && chapter !== current;
      mode.href = (full ? '?view=chapter' : '?view=all') + location.hash;
      mode.textContent = full ? 'One chapter at a time' : 'Complete reference';
      filter();
      const heading = current.querySelector('h2, h3');
      document.title = full ? 'IMI complete reference' :
        (heading?.textContent.replace(/#$/, '').trim() || 'Guide') + ' · IMI';
      target(location.hash)?.scrollIntoView();
    }}
    input.addEventListener('input', filter);
    window.addEventListener('hashchange', showChapter);
    showChapter();
  </script>
</body>
</html>
"""

if str(out_path) == "-":
    sys.stdout.buffer.write(page.encode("utf-8"))
else:
    out_path.write_text(page, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, {len(toc)} TOC entries)")
