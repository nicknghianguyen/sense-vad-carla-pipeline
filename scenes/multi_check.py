"""multi_scene (2026-10-21): per component - its key moment's place along the road, the frame it happens (trigger +
delay + key time) and how far ahead of the ego it is then (ego along-road distance; >0 = ahead), so overlapping or
too-late components show up. Usage: python3 multi_check.py DATASET_ROOT"""
import json
import sys
from pathlib import Path

for lab in sorted(Path(sys.argv[1]).glob('multi_scene/anomaly_*/labels.json')):
    L = json.load(open(lab))
    T, fps = L['tracks'], L['fps']
    trig = L['trigger_frame'] - (L.get('trim_start_frames') or 0)
    ego = [next(e for e in fr if e[0] == 'ego') for fr in T]
    # along-road distance via the ego's own path: cumulative distance travelled
    cum = [0.0]
    for a, b in zip(ego, ego[1:]):
        cum.append(cum[-1] + ((b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) ** 0.5)
    out = []
    keys = sorted(L['components'], key=lambda c: c['key_moment_a'])
    first = keys[0]['key_moment_a']
    for c in keys:
        f = min(len(T) - 1, max(0, trig + int(c['key_moment_s'] * fps)))      # (key_moment_s includes the delay)
        spot = L['ego_route_key_s'] + (c['key_moment_a'] - first)          # the key spot on the ego's route
        ego_s = L['ego_route_trigger_s'] + cum[f] - cum[trig]               # where the ego is then
        out.append(f"{c['class'][:14]}({c['side'][0]}) a={c['key_moment_a']:.0f} shift={c['shift_m']:.0f} "
                   f"t={f / fps:.1f}s ahead={spot - ego_s:.0f}m")
    print(lab.parent.name, ' | '.join(out))


def ego_view_share(L, comp_idx, comp, before=2.0, after=4.0, half_fov=45.0, max_dist=60.0):
    """Share of frames from `before` s before to `after` s after a component's key moment in which at least one of
    its actors is inside the dashcam's horizontal field of view (heading from the ego's track) and < max_dist m."""
    import math
    T, fps = L['tracks'], L['fps']
    trig = L['trigger_frame'] - (L.get('trim_start_frames') or 0)
    k = trig + int(comp['key_moment_s'] * fps)
    pre = f'{comp_idx}_{comp["class"]}_'
    seen = n = 0
    for f in range(max(1, k - int(before * fps)), min(len(T) - 1, k + int(after * fps))):
        e0 = next(e for e in T[f - 1] if e[0] == 'ego')
        e1 = next(e for e in T[f + 1] if e[0] == 'ego')
        hd = math.atan2(e1[2] - e0[2], e1[1] - e0[1])
        if math.hypot(e1[2] - e0[2], e1[1] - e0[1]) < 1e-3:
            continue                                   # standing ego: no heading from the track
        n += 1
        eg = next(e for e in T[f] if e[0] == 'ego')
        for e in T[f]:
            if not str(e[0]).startswith(pre) or str(e[0]).endswith(('bag', 'box0', 'box1', 'box2')):
                continue
            dx, dy = e[1] - eg[1], e[2] - eg[2]
            ang = abs((math.atan2(dy, dx) - hd + math.pi) % (2 * math.pi) - math.pi)
            if math.degrees(ang) < half_fov and math.hypot(dx, dy) < max_dist:
                seen += 1
                break
    return seen / n if n else None


if '-v' in sys.argv:
    for lab in sorted(Path(sys.argv[1]).glob('multi_scene/anomaly_*/labels.json')):
        L = json.load(open(lab))
        idx = {}
        for e in L['tracks'][0]:
            r = str(e[0])
            if r != 'ego':
                idx.setdefault(r.split('_', 1)[1].rsplit('_', 1)[0], r.split('_', 1)[0])
        parts = []
        for c in L['components']:
            # component index = the prefix its tracked roles carry (order of the parts after sorting by key_a)
            i = next(r.split('_', 1)[0] for r in (str(e[0]) for e in L['tracks'][0]) if r.split('_', 1)[-1].startswith(c['class']))
            s = ego_view_share(L, i, c)
            parts.append(f"{c['class'][:14]}({c['side'][0]}) dashcam {s:.0%}" if s is not None else c['class'])
        print('  ', lab.parent.name, ' | '.join(parts))
