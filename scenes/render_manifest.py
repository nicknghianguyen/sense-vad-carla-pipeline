"""Render the clips listed in a manifest (manifests/train.csv or test.csv), one at a time, then post-process.

Each manifest row is one released clip: label (= scene script), variant, seed, site, weather, extra flags
(the per-clip exceptions), the released frame counts and anomaly interval, the trims and a note. The command for
a row is:

    python3 <label>.py --seed S --variant V --weather W [--site SITE] <extra_args>
                       --view both --frames none --no-display --out OUT [your --pass-through flags]

After rendering: trim_start.py (20 frames), trim_end.py for rows with trim_end > 0, then make_annotations.py.
Existing clips (labels.json present) are skipped, so re-running resumes after a crash.

Usage:
  python3 render_manifest.py ../manifests/train.csv --out ../dataset_train
  python3 render_manifest.py ../manifests/test.csv --out ../dataset_test --only bag_theft/anomaly_012
  python3 render_manifest.py ../manifests/train.csv --labels bag_theft,crowd_chaos --dry-run
  python3 render_manifest.py ../manifests/train.csv --out /tmp/x --only bag_theft/anomaly_003 -- --boxes
Everything after `--` is passed to every scene (e.g. extras flags such as --rig or --boxes).

Notes:
- The current code renders some clips differently from the released ones (rows with a note); see
  docs/REPRODUCE.md. CARLA re-renders are close but not bit-identical even with the same code.
- One CARLA server, one render at a time. Never run trim_start.py on a folder a render is writing into.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STANDALONE_SITE = {'av_dead_end', 'child_chase_game'}       # these pick their own site unless --site is given
FILTER = ('pkg_resources', 'resource_stream', 'pygame community', 'pygame ', '  frame ', 'mpeg4', 'libx264')


def command(row, out, passthrough):
    cmd = [sys.executable, str(HERE / f'{row["label"]}.py'), '--seed', row['seed'], '--variant', row['variant'],
           '--weather', row['weather']]
    if row['site']:
        cmd += ['--site', row['site']]
    cmd += row['extra_args'].split()
    cmd += ['--view', 'both', '--frames', 'none', '--no-display', '--out', str(out)]
    return cmd + passthrough


def clip_id(row):
    return f'{row["label"]}/{row["variant"]}_{int(row["seed"]):03d}'


def main():
    argv = sys.argv[1:]
    passthrough = []
    if '--' in argv:
        k = argv.index('--')
        argv, passthrough = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('manifest')
    ap.add_argument('--out', default=None, help='dataset root (default <repo>/dataset_<split>)')
    ap.add_argument('--only', default='', help='comma list of label/variant_NNN')
    ap.add_argument('--labels', default='', help='comma list of labels')
    ap.add_argument('--dry-run', action='store_true', help='print the commands only')
    ap.add_argument('--no-post', action='store_true', help='skip trims and annotations')
    a = ap.parse_args(argv)

    rows = list(csv.DictReader(open(a.manifest)))
    split = rows[0]['split'] if rows else 'set'
    out = Path(a.out) if a.out else HERE.parent / f'dataset_{split}'
    only = {s.strip() for s in a.only.split(',') if s.strip()}
    labels = {s.strip() for s in a.labels.split(',') if s.strip()}
    rows = [r for r in rows if (not only or clip_id(r) in only) and (not labels or r['label'] in labels)]
    if only - {clip_id(r) for r in rows}:
        sys.exit(f'not in the manifest: {sorted(only - {clip_id(r) for r in rows})}')
    print(f'{len(rows)} clips -> {out}', flush=True)

    failed = []
    for k, r in enumerate(rows, 1):
        cmd = command(r, out, passthrough)
        if a.dry_run:
            print(' '.join(cmd[1:]))
            continue
        if (out / clip_id(r) / 'labels.json').exists():
            print(f'--- [{k}/{len(rows)}] skip {clip_id(r)} (exists)', flush=True)
            continue
        print(f'=== [{k}/{len(rows)}] {clip_id(r)}' + (f'  (note: {r["note"]})' if r['note'] else ''), flush=True)
        p = subprocess.Popen(cmd, cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if not any(f in line for f in FILTER):
                print(line, end='', flush=True)
        if p.wait() != 0:
            failed.append(clip_id(r))
            print(f'!!! FAILED {clip_id(r)}', flush=True)
    if a.dry_run or a.no_post:
        return
    if failed:
        print(f'{len(failed)} failed (re-run to retry): {failed}')
    py = sys.executable
    trims = {int(r['trim_start']) for r in rows} - {0}
    for n in sorted(trims):
        subprocess.run([py, str(HERE / 'trim_start.py'), str(out), '--frames', str(n)], cwd=HERE)
    for r in rows:
        run = out / clip_id(r)
        if int(r['trim_end']) and (run / 'labels.json').exists() and '"trim_end_frames"' not in (run / 'labels.json').read_text():
            subprocess.run([py, str(HERE / 'trim_end.py'), str(run), '--frames', r['trim_end']], cwd=HERE)
    subprocess.run([py, str(HERE / 'make_annotations.py'), str(out), str(out / f'temporal_annotation_{split}.txt')],
                   cwd=HERE)
    print(f'MANIFEST_DONE -> {out}')


if __name__ == '__main__':
    main()
