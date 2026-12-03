"""Where an actor is relative to the ego dashcam during the anomaly, from labels.json tracks (kit scenes).

Usage: python3 view_check.py ROLE LABELS.json [LABELS.json ...]
  ROLE = a role from the clip's tracks (e.g. bag, victim, pedestrian, child); `--list` prints the roles of each clip.
For each anomaly clip: at the anomaly start and +2 s / +4 s, the actor's distance ahead of the ego (m), sideways
(+ right) and bearing (deg), and the seconds it is inside the dashcam's +-45 deg view (ahead > 1 m) from the anomaly
start to the end of the clip. Rule of thumb (2026-10-21 fixes): the event should start >= ~20 m ahead, within
~35 deg, and stay in view >= 4 s. The ego heading is taken over >= 2 m of its own travel (a stopped ego has none).
"""
import argparse
import json
import math


def heading(t, i):
    e = {r[0]: r for r in t[i]}['ego']
    for j in range(i + 1, len(t)):
        q = {r[0]: r for r in t[j]}['ego']
        if math.hypot(q[1] - e[1], q[2] - e[2]) >= 2.0:
            return math.atan2(q[2] - e[2], q[1] - e[1])
    for j in range(i - 1, -1, -1):
        q = {r[0]: r for r in t[j]}['ego']
        if math.hypot(q[1] - e[1], q[2] - e[2]) >= 2.0:
            return math.atan2(e[2] - q[2], e[1] - q[1])
    return 0.0


def rel(t, i, role):
    d = {r[0]: r for r in t[i]}
    e, o, h = d['ego'], d[role], heading(t, i)
    dx, dy = o[1] - e[1], o[2] - e[2]
    fw = dx * math.cos(h) + dy * math.sin(h)
    rt = -dx * math.sin(h) + dy * math.cos(h)
    return fw, rt, math.degrees(math.atan2(rt, fw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('role', nargs='?', help='tracked role to check (not needed with --list)')
    ap.add_argument('labels', nargs='+')
    ap.add_argument('--list', action='store_true', help='print the tracked roles of each clip and exit')
    a = ap.parse_args()
    if a.role and not a.list and a.role.endswith('.json'):
        a.labels.insert(0, a.role); a.role = None
    if not a.role and not a.list:
        ap.error('give a role, or use --list to see the roles')
    if a.list and a.role and a.role.endswith('.json'):
        a.labels.insert(0, a.role)
    for p in a.labels:
        L = json.load(open(p))
        t = L.get('tracks') or []
        name = '/'.join(p.replace('\\', '/').split('/')[-3:-1])
        if not t or not t[0] or not isinstance(t[0][0], list) or not isinstance(t[0][0][0], str):
            print(f'{name}: no kit-style tracks ([role, x, y, z, speed]) - standalone scene?')
            continue
        if a.list:
            print(name, sorted({r[0] for r in t[0]}))
            continue
        s = L.get('anomaly_start_frame')
        if s is None:
            print(f'{name}: nominal clip, skipped')
            continue
        if a.role not in {r[0] for r in t[s]}:
            print(f'{name}: no role {a.role!r}; roles: {sorted({r[0] for r in t[s]})}')
            continue
        cells = []
        for off in (0, 2, 4):
            i = min(s + int(round(off / L['sim_dt'])), len(t) - 1)
            fw, rt, b = rel(t, i, a.role)
            cells.append(f'+{off}s {fw:5.1f} ahead {rt:+5.1f} side {b:+4.0f}deg')
        vis = sum(1 for i in range(s, len(t)) if (lambda r: r[0] > 1.0 and abs(r[2]) < 45.0)(rel(t, i, a.role)))
        print(f'{name:45s} {L.get("site", ""):15s} {L.get("event_side", ""):5s} | ' + ' | '.join(cells) +
              f' | in view {vis * L["sim_dt"]:.1f}s')


if __name__ == '__main__':
    main()
