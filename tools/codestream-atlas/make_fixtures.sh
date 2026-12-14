#!/bin/bash
# Builds the V4 grouped Codestream Atlas fixtures (data.js + lazy traces/*.json)
# covering all V4 wire options: rANS/ClusteredRes/Nctx, Zstd filter groups,
# Fast-LZ (misa77 & MinLZ), Quick (+ 16-bit bit-smarts), Lossy (XYB RunLevel,
# Adaptive 16x16/4x4 + 4:2:0, YCoCg Fastest SplitHuf), template palettes,
# bilevel contexts, sparse 16-bit value tables, and 64-unit parallel tiles.
#
#   make_fixtures.sh ENGINE TRACE SRC_DIR OUTDIR
set -euo pipefail
engine=$1 trace=$2 srcdir=$3 out=$4
rm -rf "$out"
mkdir -p "$out/raw" "$out/traces"

encode_and_trace() {
  local group=$1 preset=$2 src=$3
  shift 3
  local stem="${group}--${preset}"
  "$engine" encode "$@" < "$src" 2>/dev/null > "$out/raw/${stem}.imi"
  "$trace" "$out/raw/${stem}.imi" --rgba "$out/raw/${stem}.rgba" > "$out/raw/${stem}.json"
}

# 1. Axolotl Friend (vibrant vector/clipart illustration — showcases palettes, Zstd, Fast-LZ, lossy)
if [ -f "$srcdir/axolotl-friend.png" ]; then
  S="$srcdir/axolotl-friend.png"
  encode_and_trace axolotl-friend lossless-compact "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace axolotl-friend lossless-zstd    "$S" --lossless --allow-rans-v2 off --allow-zstd-groups on --effort 10
  encode_and_trace axolotl-friend fastlz-misa      "$S" --lossless --fast-lz compact --fast-lz-backend misa77 --effort 7.5
  encode_and_trace axolotl-friend fastlz-minlz     "$S" --lossless --fast-lz compact --fast-lz-backend minlz --effort 7.5
  encode_and_trace axolotl-friend fastlz-light     "$S" --lossless --fast-lz light --fast-lz-backend misa77
  encode_and_trace axolotl-friend quick            "$S" --quick
  encode_and_trace axolotl-friend lossy-xyb        "$S" --lossy --quality 60 --color xyb --entropy runlevel
  encode_and_trace axolotl-friend lossy-adaptive   "$S" --lossy --quality 60 --adaptive-partitions on --layout-2 dct8,both --layout-3 dct8,both
  encode_and_trace axolotl-friend lossy-fastest    "$S" --lossy --quality 60 --decode-speed fastest
fi

# 2. Vibrant Photo (full V4 showcase — all 11 wire options)
if [ -f "$srcdir/vibrant-photo.png" ]; then
  S="$srcdir/vibrant-photo.png"
  encode_and_trace vibrant-photo lossless-compact  "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace vibrant-photo lossless-balanced "$S" --lossless --decode-speed balanced --effort 7.5
  encode_and_trace vibrant-photo lossless-nctx     "$S" --lossless --rans-nctx on --effort 10
  encode_and_trace vibrant-photo lossless-zstd     "$S" --lossless --allow-rans-v2 off --allow-zstd-groups on --effort 10
  encode_and_trace vibrant-photo fastlz-misa       "$S" --lossless --fast-lz compact --fast-lz-backend misa77 --effort 7.5
  encode_and_trace vibrant-photo fastlz-minlz      "$S" --lossless --fast-lz compact --fast-lz-backend minlz --effort 7.5
  encode_and_trace vibrant-photo fastlz-light      "$S" --lossless --fast-lz light --fast-lz-backend misa77
  encode_and_trace vibrant-photo quick             "$S" --quick
  encode_and_trace vibrant-photo lossy-xyb         "$S" --lossy --quality 55 --color xyb --entropy runlevel
  encode_and_trace vibrant-photo lossy-adaptive    "$S" --lossy --quality 55 --adaptive-partitions on --layout-2 dct8,both --layout-3 dct8,both
  encode_and_trace vibrant-photo lossy-fastest     "$S" --lossy --quality 55 --decode-speed fastest
fi

# 3. Boba Tea Cup (clean colorful vector art)
if [ -f "$srcdir/boba-tea.png" ]; then
  S="$srcdir/boba-tea.png"
  encode_and_trace boba-tea lossless-compact "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace boba-tea fastlz-misa      "$S" --lossless --fast-lz compact --fast-lz-backend misa77 --effort 7.5
  encode_and_trace boba-tea fastlz-minlz     "$S" --lossless --fast-lz compact --fast-lz-backend minlz --effort 7.5
  encode_and_trace boba-tea fastlz-light     "$S" --lossless --fast-lz light --fast-lz-backend misa77
  encode_and_trace boba-tea quick            "$S" --quick
  encode_and_trace boba-tea lossy-adaptive   "$S" --lossy --quality 60 --adaptive-partitions on
fi

# 4. Desktop UI (sharp UI screenshot — Zstd/Span8/Quick shine!)
if [ -f "$srcdir/ui-desktop.png" ]; then
  S="$srcdir/ui-desktop.png"
  encode_and_trace ui-desktop lossless-compact "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace ui-desktop lossless-zstd    "$S" --lossless --allow-rans-v2 off --allow-zstd-groups on --effort 10
  encode_and_trace ui-desktop fastlz-misa      "$S" --lossless --fast-lz compact --fast-lz-backend misa77 --effort 7.5
  encode_and_trace ui-desktop fastlz-minlz     "$S" --lossless --fast-lz compact --fast-lz-backend minlz --effort 7.5
  encode_and_trace ui-desktop fastlz-light     "$S" --lossless --fast-lz light --fast-lz-backend misa77
  encode_and_trace ui-desktop quick            "$S" --quick
  encode_and_trace ui-desktop lossy-xyb        "$S" --lossy --quality 70 --color xyb --entropy runlevel
fi

# 5. Science Line Plot (crisp lines & flat background)
if [ -f "$srcdir/sci-plot.png" ]; then
  S="$srcdir/sci-plot.png"
  encode_and_trace sci-plot lossless-compact "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace sci-plot lossless-zstd    "$S" --lossless --allow-rans-v2 off --allow-zstd-groups on --effort 10
  encode_and_trace sci-plot fastlz-misa      "$S" --lossless --fast-lz compact --fast-lz-backend misa77 --effort 7.5
  encode_and_trace sci-plot fastlz-light     "$S" --lossless --fast-lz light --fast-lz-backend misa77
  encode_and_trace sci-plot quick            "$S" --quick
  encode_and_trace sci-plot lossy-xyb        "$S" --lossy --quality 70 --color xyb --entropy runlevel
fi

# 6. 16-Color Dither (Template Palettes)
if [ -f "$srcdir/dither16.png" ]; then
  S="$srcdir/dither16.png"
  encode_and_trace dither16 lossless-compact "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace dither16 lossless-nopal   "$S" --lossless --palette off --effort 7.5
  encode_and_trace dither16 fastlz-misa      "$S" --lossless --fast-lz compact --fast-lz-backend misa77
  encode_and_trace dither16 quick            "$S" --quick
fi

# 7. Two-Tone Comic Ink (Bilevel Context rANS)
if [ -f "$srcdir/bilevel.png" ]; then
  S="$srcdir/bilevel.png"
  encode_and_trace bilevel lossless-compact "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace bilevel lossless-nopal   "$S" --lossless --palette off --effort 7.5
  encode_and_trace bilevel fastlz-misa      "$S" --lossless --fast-lz compact --fast-lz-backend misa77
  encode_and_trace bilevel quick            "$S" --quick
fi

# 8. Sparse 16-Bit Detector (Value-Table Map 9 + 16-bit Quick Bit-Smarts)
if [ -f "$srcdir/sparse16.png" ]; then
  S="$srcdir/sparse16.png"
  encode_and_trace sparse16 lossless-compact     "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace sparse16 lossless-novt        "$S" --lossless --value-tables off --effort 7.5
  encode_and_trace sparse16 fastlz-misa          "$S" --lossless --fast-lz compact --fast-lz-backend misa77
  encode_and_trace sparse16 quick-bits-u16-shift "$S" --quick --quick-bits packets --sample u16 --expand shift
fi

# 9. Alpha Sprite (RGBA8 transparency + Lossy nested lossless alpha)
if [ -f "$srcdir/alpha-sprite.png" ]; then
  S="$srcdir/alpha-sprite.png"
  encode_and_trace alpha-sprite lossless-compact "$S" --lossless --decode-speed compact --effort 10
  encode_and_trace alpha-sprite fastlz-misa      "$S" --lossless --fast-lz compact --fast-lz-backend misa77
  encode_and_trace alpha-sprite fastlz-minlz     "$S" --lossless --fast-lz compact --fast-lz-backend minlz
  encode_and_trace alpha-sprite lossy-xyb        "$S" --lossy --quality 65 --color xyb --entropy runlevel
fi

# 10. 64-Unit Parallel Tile (512x512 multi-unit decode timeline)
if [ -f "$srcdir/parallel-64.png" ]; then
  S="$srcdir/parallel-64.png"
  encode_and_trace parallel-64 lossless-64units "$S" --lossless --stripe-rows 32 --column-groups 128 --effort 7.5
  encode_and_trace parallel-64 fastlz-64units   "$S" --lossless --fast-lz compact --fast-lz-backend misa77 --stripe-rows 32 --column-groups 128
  encode_and_trace parallel-64 lossy-64units    "$S" --lossy --quality 60 --stripe-block-rows 4 --column-groups 128
fi

echo "Generated $(ls "$out/raw"/*.json | wc -l) V4 Atlas traces in $out/raw"
