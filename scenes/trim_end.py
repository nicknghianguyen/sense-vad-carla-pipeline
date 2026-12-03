"""Drop the last N video frames from one rendered clip and cut labels.json to match.

Usage: python3 trim_end.py RUN_DIR [--frames 40]
RUN_DIR = <label>/<variant>_NNN with {ego,cctv}/video.mp4 + labels.json. Frame-exact (re-encode, libx264 CRF 18),
like trim_start.py. Not idempotent: labels.json gets 'trim_end_frames' and a second run is refused.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from trim_start import FRAME_KEYS, count_frames


def clamp(v, last):
    return None if v is None else min(v, last)


def trim_end(run, n):
    lab = run / 'labels.json'
    d = json.loads(lab.read_text())
    if d.get('trim_end_frames'):
        return f'!!! {run}: already end-trimmed ({d["trim_end_frames"]} frames)'
    total = d['total_frames']
    keep = total - n
    for view in d.get('views', ['ego']):
        src = run / view / 'video.mp4'
        tmp = run / view / 'video_trim.mp4'
        r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(src), '-vf',
                            f'trim=end_frame={keep},setpts=PTS-STARTPTS', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-crf', '18', '-an', str(tmp)])
        got = count_frames(tmp) if r.returncode == 0 else -1
        if got != keep:
            tmp.unlink(missing_ok=True)
            return f'!!! {run}/{view}: trimmed video has {got} frames, expected {keep}'
    for view in d.get('views', ['ego']):
        (run / view / 'video_trim.mp4').replace(run / view / 'video.mp4')
    for k in FRAME_KEYS:
        if k in d:
            d[k] = clamp(d[k], keep - 1)
    for c in d.get('components', []):
        for k in ('anomaly_start_frame', 'anomaly_end_frame'):
            c[k] = clamp(c.get(k), keep - 1)
    for k in ('frame_labels', 'tracks'):
        if k in d:
            d[k] = d[k][:keep]
    d['total_frames'] = keep
    d['trim_end_frames'] = n
    lab.write_text(json.dumps(d))
    return f'ok {run} {total} -> {keep}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--frames', type=int, default=40)
    a = ap.parse_args()
    msg = trim_end(Path(a.run), a.frames)
    print(msg)
    sys.exit(1 if msg.startswith('!!!') else 0)


if __name__ == '__main__':
    main()
