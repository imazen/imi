# Site deployment

The public site is Cloudflare Pages project `imi` served at <https://imi.imazen.org>
(`imi-8zh.pages.dev`). Immutable pyramid tiles, previews, and benchmark assets are
served from Cloudflare R2 at <https://gigapixels.imazen.org> (Pages answers byte-range
requests with full 200 responses, so range-read tile data stays on the R2 origin).

## Canonical routes

| Path on `imi.imazen.org` | Content | Producer |
|---|---|---|
| `/` and `/gigapixel/` | Gigapixel Explorer (`_redirects` sends `/` to `/gigapixel/`) | `package-gigapixel.mjs` |
| `/bundles/<fingerprint>/` | Content-addressed JS/WASM explorer bundle | `package-gigapixel.mjs` |
| `/image/image.json`, `/image/gallery.json` | Explorer catalogs (absolute `gigapixels.imazen.org` URLs) | `package-gigapixel.mjs` |
| `/imi/` | Landing, Why, QYbr paper, Encoder Lab, Benchmarks, `spec.html` | `tools/imij-wasm/web/site/` |
| `/spec/` | Rendered specification (same page as `/imi/spec.html`) | `build-spec-page.py` |
| `/codestream-atlas/` | Codestream Atlas and in-browser WASI encoder | `just build-atlas` |

Data on `gigapixels.imazen.org`: `/d/<sha256>/` (tile indexes, parts, part tables), `/p/` (previews), `/benchmarks/` (benchmark `.imi` files).

`imi/site-origin.js` exposes `window.IMI_SITE.dataOrigin` and redirects page URLs opened on the data origin to `https://imi.imazen.org`. Every stage includes a top-level `404.html` so unknown paths do not fall back to the Explorer HTML.

## Staging and publishing

A Cloudflare Pages deploy replaces the whole site snapshot. Keep one complete staged
site at `IMI_SITE` (default `~/tmp/imi-site`) and always verify before production:

```sh
# Full release flow (prepare -> preview -> publish)
just site-publish prepare --output RELEASE
just site-publish preview RELEASE
just site-publish publish RELEASE
```

Individual recipes:

| Recipe | Effect |
|---|---|
| `just site-build MANIFEST PHOTOS` | Builds a complete site into `IMI_SITE` (previous stage moved to `IMI_SITE.prev`) |
| `just site-spec` | Regenerates `spec.html` into an existing verified stage |
| `just site-atlas PHOTOS` | Rebuilds Codestream Atlas into an existing verified stage |
| `just site-check` | Verifies every section, absolute tile URLs, and zero unfilled placeholders |
| `just site-deploy [BRANCH]` | Deploys stage via Wrangler (`production` for live, any other name for preview) |
| `just site-verify URL` | Verifies deployed manifest, redirects, and asset hashes |
| `just v4-spec-page-test` | Validates generated `spec.html` anchors, links, and diagrams |

Authentication: Wrangler uses `wrangler login` or `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`. R2 uploads use `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, and `IMI_R2_ENDPOINT` (never stored in the repo or stage).

## Inputs, CORS, and caching

- **`MANIFEST`:** Gigapixel catalog written by `tools/imij-wasm/web/scripts/` with relative `/d/<sha256>/...` URLs resolved to `gigapixels.imazen.org` before bundle fingerprinting.
- **`PHOTOS`:** Atlas source directory (`1407*.png`, `5200*.png`, `7000*.png`, optional `*.hdr.png`).
- **R2 CORS:** `Access-Control-Allow-Origin: *`, allow request headers `Range`, `If-Range`, expose `Accept-Ranges`, `Content-Range`, `Content-Length`, `ETag`, `Content-Encoding`.
- **Caching:** `/bundles/*` `public, max-age=31536000, immutable`; `/gigapixel/*`, `/imi/*`, `/codestream-atlas/*` `no-cache`; `/spec/*` `public, max-age=300`.
