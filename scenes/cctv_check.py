"""How much of the anomaly the CCTV camera sees (2026-10-21), from labels.json alone: every anomaly frame, the
scene's actors (all tracked roles but the ego and carried props) are projected into the CCTV image with the stored
intrinsics / extrinsics. A frame counts as seen when at least one actor's centre is inside the image (5 % margin),
in front of the camera and < 60 m away.
Reported for the whole anomaly (to the end of the clip) and for its first 8 s (the onset a static camera must
show; a chase runs 60+ m by the end).
Usage: python3 cctv_check.py DATASET_ROOT [-v]"""
import json
import sys
from pathlib import Path

import numpy as np

SKIP = ('ego', 'bag', 'box')


def seen_share(L, view='cctv', max_dist=60.0, first_s=None):
    cam = L.get('cameras', {}).get(view)
    T = L['tracks']
    if cam is None or not T or not isinstance(T[0][0], list) or not isinstance(T[0][0][0], str):
        return None                          # no CCTV, or child_chase_game / av_dead_end track formats
    a, b = L.get('anomaly_start_frame'), L.get('anomaly_end_frame')
    if a is None:
        return None
    if first_s is not None:
        b = min(b, a + int(first_s * L['fps']))
    W2C = np.array(cam['world_to_camera'])
    f, cx, cy, w, h = cam['K'][0][0], cam['K'][0][2], cam['K'][1][2], cam['width'], cam['height']
    seen = n = 0
    for fr in T[a:b + 1]:
        n += 1
        for e in fr:
            role = str(e[0])
            if any(role == s or role.endswith('_' + s) or role.startswith(s) for s in SKIP):
                continue
            p = W2C @ np.array([e[1], e[2], e[3], 1.0])
            if not (0.5 < p[0] < max_dist):
                continue
            u, v = f * p[1] / p[0] + cx, -f * p[2] / p[0] + cy
            if -0.05 * w < u < 1.05 * w and -0.05 * h < v < 1.05 * h:
                seen += 1
                break
    return seen / n if n else None


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(f'usage: {sys.argv[0]} <dataset or output root> [-v]')
    root, verbose = Path(sys.argv[1]), '-v' in sys.argv
    if not any(root.glob('*/anomaly_*/labels.json')):
        sys.exit(f'no clips found under {root} (expected <root>/<label>/<variant>_NNN/labels.json)')
    per = {}
    for lab in sorted(root.glob('*/anomaly_*/labels.json')):
        L = json.load(open(lab))
        s = seen_share(L)
        if s is None:
            continue
        per.setdefault(lab.parent.parent.name, []).append((lab.parent.name, s, seen_share(L, first_s=8.0)))
    for cls, v in sorted(per.items()):
        sh, on = [x for _, x, _ in v], [y for _, _, y in v]
        low = [f'{n[-3:]}:{x:.0%}/{y:.0%}' for n, x, y in v if x < 0.5 or y < 0.8]
        print(f'{cls:30s} whole anomaly mean {np.mean(sh):4.0%} min {min(sh):4.0%} | first 8 s mean {np.mean(on):4.0%} '
              f'min {min(on):4.0%}' + (f'  low (whole/first 8 s): {low}' if verbose and low else ''))
