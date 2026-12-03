"""Drop the first N video frames (spawn settle) from rendered clips and shift labels.json to match.

Usage: python3 trim_start.py ROOT [--frames 20] [--jobs 6]
ROOT contains <label>/<variant>_NNN/{ego,cctv}/video.mp4 + labels.json. Frame-exact (re-encode, libx264 CRF 18).
Idempotent: labels.json gets 'trim_start_frames'; already-trimmed runs are skipped.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FRAME_KEYS = ('anomaly_start_frame', 'anomaly_end_frame', 'trigger_frame', 'ego_key_frame', 'game_start_frame')


def count_frames(p):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0', '-show_entries',
                          'stream=nb_read_packets', '-of', 'csv=p=0', str(p)], capture_output=True, text=True).stdout
    return int(out.strip() or -1)


def shift(v, n):
    return None if v is None else max(0, v - n)


def _renumber(folder, pattern, n):
    """Drop files for frames < n in folder (named NNNNNN.ext) and renumber the rest from 000000."""
    files = sorted(folder.glob(pattern))
    for f in files:
        k = int(f.stem)
        if k < n:
            f.unlink()
    for f in sorted(folder.glob(pattern)):
        f.rename(f.with_name(f'{int(f.stem) - n:06d}{f.suffix}'))


def trim_extras(run, d, n):
    """Outputs of the optional extras (extras.py): per-frame sensor files, CSVs, events, boxes.json."""
    outs = (d.get('customization') or {}).get('outputs', {})
    for name, o in outs.items():
        if name == 'boxes':
            p = run / 'boxes.json'
            if p.exists():
                b = json.loads(p.read_text())
                b['cameras'] = {c: rows[n:] for c, rows in b['cameras'].items()}
                p.write_text(json.dumps(b))
            continue
        folder = run / name
        if not folder.is_dir():
            continue
        for sub, pat in ((folder, '[0-9]*.npy'), (folder / 'data', '[0-9]*.npy'), (folder / 'data', '[0-9]*.npz')):
            if sub.is_dir():
                _renumber(sub, pat, n)
        csvp = folder / 'data.csv'
        if csvp.exists():
            lines = csvp.read_text().splitlines()
            keep = [lines[0]] + [','.join([str(int(l.split(',')[0]) - n)] + l.split(',')[1:])
                                 for l in lines[1:] if int(l.split(',')[0]) >= n]
            csvp.write_text('\n'.join(keep) + '\n')
        ev = folder / 'events.json'
        if ev.exists():
            rows = json.loads(ev.read_text())
            for r in rows:
                if r.get('frame') is not None:
                    r['frame'] -= n
            ev.write_text(json.dumps([r for r in rows if r.get('frame') is None or r['frame'] >= 0], indent=1))
    rl = (d.get('customization') or {}).get('record_log')
    if rl and 'frame0_offset_s' in rl:     # replay_render.py starts the replay at the first kept frame
        rl['frame0_offset_s'] = round(rl['frame0_offset_s'] + n * d['sim_dt'], 4)


def trim_run(run, n):
    lab = run / 'labels.json'
    d = json.loads(lab.read_text())
    if d.get('trim_start_frames'):
        return f'skip {run}'
    if d.get('anomaly_start_frame') is not None and d['anomaly_start_frame'] < n:
        return f'!!! {run}: anomaly starts at frame {d["anomaly_start_frame"]} < {n}, not trimmed'
    total = d['total_frames']
    views = d.get('views', ['ego'])
    # 2026-10-24: --control-cams views (ego_depth, ego_seg) have raw PNG frames and no video
    vids = [v for v in views if (run / v / 'video.mp4').exists()]
    pngs = [v for v in views if v not in vids]
    for view in pngs:
        got = len(list((run / view / 'frames').glob('*.png')))
        if got != total:
            return f'!!! {run}/{view}: {got} PNG frames, expected {total}'
    for view in vids:
        src = run / view / 'video.mp4'
        tmp = run / view / 'video_trim.mp4'
        r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(src), '-vf',
                            f'trim=start_frame={n},setpts=PTS-STARTPTS', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-crf', '18', '-an', str(tmp)])
        got = count_frames(tmp) if r.returncode == 0 else -1
        if got != total - n:
            for v in vids:
                (run / v / 'video_trim.mp4').unlink(missing_ok=True)
            return f'!!! {run}/{view}: trimmed video has {got} frames, expected {total - n}'
    for view in vids:
        (run / view / 'video_trim.mp4').replace(run / view / 'video.mp4')
    for view in pngs:             # drop the first n frames, renumber the rest from 000000
        frames = sorted((run / view / 'frames').glob('*.png'))
        for f in frames[:n]:
            f.unlink()
        for k, f in enumerate(frames[n:]):
            f.rename(f.with_name(f'{k:06d}.png'))
    trim_extras(run, d, n)
    for k in FRAME_KEYS:
        if k in d:
            d[k] = shift(d[k], n)
    if 'reversal_frames' in d:
        d['reversal_frames'] = [shift(v, n) for v in d['reversal_frames']]
    for c in d.get('components', []):
        for k in ('anomaly_start_frame', 'anomaly_end_frame'):
            c[k] = shift(c.get(k), n)
    for k in ('frame_labels', 'tracks'):
        if k in d:
            d[k] = d[k][n:]
    d['total_frames'] = total - n
    d['trim_start_frames'] = n
    d['trim_note'] = (f'first {n} rendered frames (spawn settle) removed; every frame index above is relative to the '
                      f'trimmed video (original index - {n})')
    lab.write_text(json.dumps(d))
    return f'ok {run} {total} -> {total - n}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--frames', type=int, default=20)
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    runs = sorted(p.parent for p in Path(a.root).glob('*/*_[0-9][0-9][0-9]/labels.json'))
    print(f'{len(runs)} runs', flush=True)
    bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for msg in ex.map(lambda r: trim_run(r, a.frames), runs):
            print(msg, flush=True)
            bad += msg.startswith('!!!')
    print(f'TRIM_DONE problems={bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
