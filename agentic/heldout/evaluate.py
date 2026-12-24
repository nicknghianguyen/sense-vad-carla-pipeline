"""Role-agnostic scoring of a clip against a hidden held-out contract, identical for our clips and ChatScene renders.

A contract binds variables to actor kinds; the clip passes when some assignment of DISTINCT non-ego actors of those
kinds satisfies every check. The best assignment (most checks passed) is reported either way. Metrics come from
agentic.evidence.eval_check (the pipeline's own evaluator) plus evaluation-only metrics defined here, which the
pipeline's prompts never mention.

  labels_ours(clip_dir)            labels.json (+ road_probe.json) of one rendered clip of ours
  labels_chatscene(render_dir)     ChatScene tracks.json/result.json converted to the same layout (object 0 = ego)
  score(L, case)                   {'pass', 'binding', 'checks', 'n_ok', 'n'}
"""
import itertools
import json
import math
from pathlib import Path

from agentic import evidence
from agentic.motion_checks import BIKES

MOTORBIKES = ('vespa', 'yamaha', 'harley', 'kawasaki')
NOT_CAR = ('carlacola', 'cybertruck', 'firetruck', 'sprinter', 'ambulance', 't2', 'hgv', 'bus')
EXTRA = {'displacement_m': 'largest distance (m) of role from its own position at the trigger'}
# Scoring overrides of pipeline metrics (2026-12-21, before set B ran; set A rescored with them): the pipeline's
# xy_max_speed is the max of single-frame (0.039 s) speeds, which 1 cm track rounding and walker animation jitter push
# several m/s too high (set A v7: a nominal walker at a steady 1.2-1.3 m/s read 3.4 m/s). Scoring uses the fastest
# 0.5 s average instead.
WINDOW_S = 0.5


def kinds(bp):
    """Every kind a blueprint id satisfies."""
    bp = bp or ''
    if bp.startswith('walker.'):
        return {'walker'}
    if bp.startswith('static.'):
        return {'prop'}
    if not bp.startswith('vehicle.'):
        return set()
    if bp in BIKES:
        return {'bicycle'}
    if any(m in bp for m in MOTORBIKES):
        return {'motorbike'}
    out = {'vehicle'}
    if 'police' in bp:
        out |= {'police', 'car'}
    elif not any(x in bp for x in NOT_CAR):
        out.add('car')
    return out


def labels_ours(clip):
    L = evidence.load_labels(clip)
    return L


def labels_chatscene(render):
    """ChatScene render dir -> labels-like dict. Object 0 of every Scenic scene is the ego (chatscene_render.py)."""
    render = Path(render)
    rows = json.loads((render / 'tracks.json').read_text())
    res = json.loads((render / 'result.json').read_text()) if (render / 'result.json').exists() else {}
    names, types = {}, {}
    T = []
    for row in rows:
        fr = []
        for k, a in enumerate(row['actors']):
            if a['id'] not in names:
                names[a['id']] = 'ego' if (not names and k == 0) else f"actor{len(names)}"
                types[names[a['id']]] = a['type']
            x, y, z = a['position']
            fr.append([names[a['id']], x, y, z, a.get('speed', 0.0)])
        T.append(fr)
    town = (res.get('sampled_params') or {}).get('carla_map')
    L = {'tracks': T, 'actor_types': {r: t for r, t in types.items() if r != 'ego'}, 'sim_dt': res.get('timestep', .039),
         'trigger_frame': 0, 'town': town, 'track_format': '[role, x, y, z, speed_mps] per tracked actor',
         'source': 'chatscene'}
    probe = render.parent / 'eval' / 'road_probe.json'
    if probe.exists():
        L['road_probe'] = json.loads(probe.read_text())
    return L


def _displacement(L, role):
    S = [p for _, p in evidence._series(L, role) if p]
    if not S:
        return None
    return max(math.sqrt((p[1] - S[0][1]) ** 2 + (p[2] - S[0][2]) ** 2) for p in S)


def _windowed_speed(L, role):
    S = [(i, p) for i, p in evidence._series(L, role) if p]
    if len(S) < 2:
        return None
    dt = L.get('sim_dt') or .039
    lag = max(1, round(WINDOW_S / dt))
    best = None
    for k in range(len(S)):
        j = next((m for m in range(k + 1, len(S)) if S[m][0] - S[k][0] >= lag), None)
        if j is None:
            break
        v = math.sqrt((S[j][1][1] - S[k][1][1]) ** 2 + (S[j][1][2] - S[k][1][2]) ** 2) / ((S[j][0] - S[k][0]) * dt)
        best = v if best is None or v > best else best
    return best


def _check(L, c, role, other, cache):
    key = (c['metric'], role, other, c['op'], c['value'])
    if key not in cache:
        if c['metric'] == 'xy_max_speed':
            x = _windowed_speed(L, role)
            ok = x is not None and evidence.OPS[c['op']](x, c['value'])
            cache[key] = (ok, x, f"xy_max_speed[0.5 s]({role}) = {x if x is None else round(x, 2)}, need {c['op']} {c['value']}")
        elif c['metric'] == 'displacement_m':
            x = _displacement(L, role)
            ok = x is not None and evidence.OPS[c['op']](x, c['value'])
            msg = f"displacement_m({role}) = {x if x is None else round(x, 2)}, need {c['op']} {c['value']}"
            cache[key] = (ok, x, msg)
        else:
            chk = {'metric': c['metric'], 'role': role, 'op': c['op'], 'value': c['value']}
            if other:
                chk['other'] = other
            try:
                cache[key] = evidence.eval_check(L, chk, 'cctv')
            except Exception as exc:                       # missing evidence is a failed check, never a crash
                cache[key] = (False, None, f"{c['metric']}({role}): {type(exc).__name__}: {exc}")
    return cache[key]


def candidates(L):
    """{role: kinds} of every non-ego actor with a known blueprint."""
    types = dict(L.get('actor_types') or {})
    present = {r[0] for fr in (L.get('tracks') or []) for r in fr if isinstance(r, list)}
    return {r: kinds(types.get(r)) for r in sorted(present) if r != 'ego' and types.get(r)}


def score(L, case):
    vars_, checks = case['vars'], case['checks']
    cand = candidates(L)
    pools = [[r for r, k in cand.items() if kind in k] for kind in vars_.values()]
    names = list(vars_)
    best, cache = None, {}
    if all(pools):
        for combo in itertools.product(*pools):
            if len(set(combo)) < len(combo):
                continue
            b = dict(zip(names, combo))
            res = [(_check(L, c, b[c['var']], b.get(c.get('other')), cache), c) for c in checks]
            n_ok = sum(1 for (ok, _, _), _ in res if ok)
            if best is None or n_ok > best['n_ok']:
                best = {'binding': b, 'n_ok': n_ok, 'checks': [m for (_, _, m), _ in res],
                        'ok': [bool(ok) for (ok, _, _), _ in res]}
                if n_ok == len(checks):
                    break
    if best is None:
        need = {k: v for k, v in vars_.items()}
        return {'pass': False, 'binding': None, 'n_ok': 0, 'n': len(checks), 'checks': [],
                'reason': f'no assignment: needs {need}, actors {cand}'}
    return {'pass': best['n_ok'] == len(checks), 'binding': best['binding'], 'n_ok': best['n_ok'], 'n': len(checks),
            'checks': best['checks'], 'ok': best['ok']}
