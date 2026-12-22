#!/usr/bin/env python3
"""Packs codestream traces, decoded RGBA8 pixels and V4/shared specification sections into
data.js (and optional lazy traces/*.json) for the Codestream Atlas viewer."""
import argparse
import base64
import glob
import json
import os
import re
import sys
from pathlib import Path


def parse_specs(spec_md):
    sections = {}
    for prefix, path in [('', spec_md), ('V4:', os.path.join(os.path.dirname(spec_md), 'SPEC_V1.md'))]:
        cur, buf = None, []
        with open(path, encoding='utf-8') as spec_input:
            for line in spec_input:
                m = re.match(r'^(#{2,3}) (\d+(?:\.\d+)*)\.? (.*)$', line.rstrip())
                if m:
                    if cur:
                        sections[cur]['text'] = ''.join(buf).strip()
                    cur = prefix + m.group(2)
                    buf = []
                    sections[cur] = {'title': m.group(3)}
                elif re.match(r'^#{1,3} ', line):
                    if cur:
                        sections[cur]['text'] = ''.join(buf).strip()
                    cur = None
                    buf = []
                elif cur:
                    buf.append(line)
            if cur:
                sections[cur]['text'] = ''.join(buf).strip()
    sections['LOSSY'] = {
        'title': 'Lossy unit records (docs/LOSSY.md)',
        'text': 'SPEC 2.8 specifies the lossy payload head; the lossy unit record (DC, alpha and AC records) and its semantics are specified in docs/LOSSY.md. This view is generated from the decoder that reads them.',
    }
    return sections


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('traces_dir')
    p.add_argument('spec_md')
    p.add_argument('out')
    p.add_argument('source_pngs', nargs='*')
    p.add_argument('--split-traces', dest='split_traces', default=None,
                   help='Write per-example trace JSON files into this directory and keep data.js lightweight')
    p.add_argument('--groups', dest='groups_json', default=None,
                   help='Optional JSON describing grouped image cards and preset metadata')
    args = p.parse_args()

    sections = parse_specs(args.spec_md)
    meta_path = os.path.join(args.traces_dir, 'profile-meta.json')
    profile_meta = json.load(open(meta_path)) if os.path.exists(meta_path) else None
    groups_meta = json.load(open(args.groups_json)) if args.groups_json and os.path.exists(args.groups_json) else None
    preset_meta = (groups_meta or {}).get('presets', {})
    group_list = (groups_meta or {}).get('groups', [])

    split_dir = Path(args.split_traces) if args.split_traces else None
    if split_dir:
        split_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for f in sorted(glob.glob(os.path.join(args.traces_dir, '*.json'))):
        bn = os.path.basename(f)
        if '.prof' in bn or bn in ('profile-meta.json', 'groups.json'):
            continue
        t = json.load(open(f))
        stem = bn[:-5]
        runs = {}
        for pf in glob.glob(os.path.join(args.traces_dir, stem + '.prof*.json')):
            runs[pf[:-5].rsplit('.prof', 1)[1]] = json.load(open(pf))
        if runs:
            t['timing'] = {'native': dict(profile_meta or {}, runs=runs)}
        raw = os.path.join(args.traces_dir, stem + '.rgba')
        if os.path.exists(raw):
            t['rgba'] = base64.b64encode(open(raw, 'rb').read()).decode()

        pm = preset_meta.get(stem, {})
        group_id = pm.get('groupId') or stem.split('--', 1)[0]
        preset_id = pm.get('presetId') or (stem.split('--', 1)[1] if '--' in stem else (stem.split('-', 1)[1] if '-' in stem else stem))
        t['id'] = stem
        t['groupId'] = group_id
        t['presetId'] = preset_id
        if 'presetLabel' in pm:
            t['presetLabel'] = pm['presetLabel']
        if 'track' in pm:
            t['track'] = pm['track']
        if 'tech' in pm:
            t['tech'] = pm['tech']
        t['name'] = pm.get('name') or f"{group_id} · {pm.get('presetLabel', preset_id)}"

        if split_dir:
            trace_rel = f"traces/{stem}.json"
            (split_dir / f"{stem}.json").write_text(json.dumps(t, separators=(',', ':')))
            im = t.get('image') or {}
            px = (im.get('width') or 0) * (im.get('height') or 0)
            fbytes = (t.get('file') or {}).get('bytes', 0)
            summary = {
                'id': stem,
                'groupId': group_id,
                'presetId': preset_id,
                'presetLabel': t.get('presetLabel', preset_id),
                'track': t.get('track', 'lossless'),
                'tech': t.get('tech', ''),
                'name': t['name'],
                'image': im,
                'file': {'bytes': fbytes},
                'bpp': round((fbytes * 8.0) / px, 3) if px else None,
                'decode': t.get('decode', 'ok'),
                'traceUrl': trace_rel,
            }
            files.append(summary)
        else:
            files.append(t)

    group_by_id = {g['id']: g for g in group_list}
    sources = []
    for pth in args.source_pngs:
        stem = os.path.basename(pth)[:-4]
        g = group_by_id.get(stem, {})
        sources.append({
            'name': stem,
            'title': g.get('title', stem),
            'category': g.get('category', ''),
            'blurb': g.get('blurb', ''),
            'png': base64.b64encode(open(pth, 'rb').read()).decode(),
        })

    payload = {'files': files, 'spec': sections, 'sources': sources}
    if split_dir:
        payload['format'] = 'v4-grouped/1'
        if group_list:
            payload['groups'] = group_list

    with open(args.out, 'w', encoding='utf-8') as out_f:
        out_f.write('window.ATLAS=' + json.dumps(payload, separators=(',', ':')) + ';\n')
    print(len(files), 'files', len(sections), 'sections', len(sources), 'sources',
          os.path.getsize(args.out), 'bytes', ('(split)' if split_dir else '(inline)'))


if __name__ == '__main__':
    main()
