"""Write a UCF-Crime-style temporal annotation .txt for a dataset root.

Usage: python3 make_annotations.py ROOT OUT.txt [--no-check]
ROOT contains <label>/<variant>_NNN/{ego,cctv}/video.mp4 + labels.json. One line per video:

    <label>/<variant>_NNN/<view>/video.mp4 <class> <start1> <end1> [<start2> <end2> ...]

class = the label for anomaly clips, Normal for nominal clips. Frames are 0-based indices into the (trimmed) video,
end inclusive, taken from the runs of 1 in labels.json frame_labels (a multi_scene clip can have several).
Unused pairs are -1 -1; every line has the same number of columns (at least 2 pairs).
The check compares each video's frame count (ffprobe) with total_frames / len(frame_labels).
"""
import argparse
import json
import sys
from pathlib import Path

from trim_start import count_frames


def intervals(flags):
    out, start = [], None
    for i, f in enumerate(flags + [0]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('out')
    ap.add_argument('--no-check', action='store_true', help='skip the ffprobe frame-count check')
    a = ap.parse_args()
    root = Path(a.root)
    rows, bad = [], 0
    for lab in sorted(root.glob('*/*_[0-9][0-9][0-9]/labels.json')):
        run = lab.parent
        d = json.loads(lab.read_text())
        flags = d['frame_labels']
        iv = intervals(flags)
        anomaly = d['variant'] == 'anomaly'
        msgs = []
        if len(flags) != d['total_frames']:
            msgs.append(f'{len(flags)} frame labels, total_frames {d["total_frames"]}')
        if anomaly != bool(iv):
            msgs.append(f'{d["variant"]} clip with {len(iv)} anomaly intervals')
        for view in d.get('views', ['ego']):
            video = run / view / 'video.mp4'
            if not video.exists():
                msgs.append(f'missing {view}/video.mp4')
                continue
            if not a.no_check and count_frames(video) != len(flags):
                msgs.append(f'{view}/video.mp4 has {count_frames(video)} frames, labels {len(flags)}')
            rows.append((video.relative_to(root).as_posix(), run.parent.name if anomaly else 'Normal', iv))
        if msgs:
            bad += 1
            print(f'!!! {run}: ' + '; '.join(msgs))
    pairs = max([2] + [len(iv) for _, _, iv in rows])
    with open(a.out, 'w') as f:
        for path, cls, iv in rows:
            cols = [str(v) for s_e in iv for v in s_e] + ['-1'] * (2 * (pairs - len(iv)))
            f.write(' '.join([path, cls] + cols) + '\n')
    n_anom = sum(1 for _, c, _ in rows if c != 'Normal')
    print(f'{a.out}: {len(rows)} videos ({n_anom} anomaly, {len(rows) - n_anom} normal), {pairs} interval pairs/line, '
          f'problems={bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
