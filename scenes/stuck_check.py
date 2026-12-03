"""Flag walkers stuck on objects, from the labels.json tracks (phase 2c, 2026-10-21).
jam  : a 3 s window after the trigger in which the walker's actual path is < 30 % of what its recorded speed
       implies (and the recorded speed averages > 0.5 m/s): it is pushing against something. Strolling back and forth
       and deliberate standing are not flagged.
lift : z rises >= 0.2 m within 0.5 s and stays up >= 1 s (stepped up onto an object or a person; a sloped
       sidewalk rises gradually and is not flagged). The carried child (child_abduction) and person_carried (person_being_carried) are lifted by design.
pre  : share of the frames before the trigger with speed < 0.15 m/s (standing still).
Usage: python3 stuck_check.py DATASET_ROOT [-v]"""
import json
import sys
from pathlib import Path

SKIP = ('bag', 'box', 'car', 'bike', 'ego')


def check(path):
    L = json.load(open(path))
    T, fps = L['tracks'], L['fps']
    if not isinstance(T[0][0], list) or not isinstance(T[0][0][0], str):
        return {}, []          # child_chase_game / av_dead_end: other track formats
    trig = max(0, (L.get('trigger_frame') or 0) - (L.get('trim_start_frames') or 0))
    res, pres = {}, []
    for r in [e[0] for e in T[0] if not e[0].startswith(SKIP)]:
        pts = [next((e for e in fr if e[0] == r), None) for fr in T]
        if any(p is None for p in pts):
            continue
        step = [((b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) ** 0.5 for a, b in zip(pts, pts[1:])]
        W, jam = int(3 * fps), 0
        for k in range(trig, len(step) - W, int(fps / 2)):
            path = sum(step[k:k + W])
            vavg = sum(min(p[4], 6.5) for p in pts[k:k + W]) / W     # (launch spikes, reset by kit.run, excluded)
            if vavg > 0.5 and path < 0.3 * vavg * W / fps:
                jam += 1
        h, keep, lift, k = int(0.5 * fps), int(1.0 * fps), 0, 0
        while k < len(pts) - h - keep:
            base = pts[k][3]
            if pts[k + h][3] - base >= 0.2 and min(p[3] for p in pts[k + h:k + h + keep]) - base >= 0.15:
                lift += 1
                k += h + keep
            else:
                k += 1
        pre = sum(p[4] < 0.15 for p in pts[:trig]) / trig if trig else None
        if pre is not None:
            pres.append(pre)
        res[r] = (lift, jam, pre)
    return res, pres


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(f'usage: {sys.argv[0]} <dataset or output root> [-v]')
    root, verbose = Path(sys.argv[1]), '-v' in sys.argv
    if not any(root.glob('*/*/labels.json')):
        sys.exit(f'no clips found under {root} (expected <root>/<label>/<variant>_NNN/labels.json)')
    n = bad = 0
    allpre, per_cls = [], {}
    for lab in sorted(root.glob('*/*/labels.json')):
        res, pres = check(lab)
        if not res:
            continue
        n += 1
        allpre += pres
        cls = lab.parent.parent.name
        c = per_cls.setdefault(cls, [0, 0, []])
        c[0] += 1
        c[2] += pres
        carried = cls in ('child_abduction', 'multi_scene', 'person_being_carried')
        flags = {r: v for r, v in res.items() if v[1] > 0 or (v[0] > 0 and not (carried and ('child' in r or r == 'person_carried')))}
        if flags:
            bad += 1
            c[1] += 1
            if verbose:
                print(f'{cls}/{lab.parent.name}: ' + ', '.join(f'{r}(lift {v[0]}, jam {v[1]})' for r, v in flags.items()))
    for cls, (k, b, p) in sorted(per_cls.items()):
        print(f'{cls:30s} flagged {b:2d}/{k:2d}   pre-trigger still {sum(p) / max(1, len(p)):4.0%}')
    print(f'TOTAL flagged {bad}/{n}; mean pre-trigger still share {sum(allpre) / max(1, len(allpre)):.0%}')
