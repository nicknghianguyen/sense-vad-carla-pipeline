"""Evidence for the auditor, from a rendered clip: per-frame visibility of the main actor in each camera (from the
labels.json tracks and camera parameters), frames sampled where the anomaly is actually on screen, and a compact
metrics dict. Frame indices are those of the trimmed video."""
import json
import math
import subprocess
from pathlib import Path

PROP_ROLES = ('bag', 'box', 'case', 'prop')


def load_labels(clip):
    return json.loads((Path(clip) / 'labels.json').read_text())


def _frame_roles(L, i):
    return {r[0]: r for r in L['tracks'][i]} if L.get('tracks') and isinstance(L['tracks'][0], list) else {}


def _ego_heading(L, i):
    T = L['tracks']
    e = _frame_roles(L, i).get('ego')
    if not e:
        return None
    for j in range(i + 1, len(T)):                      # heading over >= 2 m of the ego's own travel
        q = _frame_roles(L, j).get('ego')
        if q and math.hypot(q[1] - e[1], q[2] - e[2]) >= 2.0:
            return math.atan2(q[2] - e[2], q[1] - e[1])
    for j in range(i - 1, -1, -1):
        q = _frame_roles(L, j).get('ego')
        if q and math.hypot(q[1] - e[1], q[2] - e[2]) >= 2.0:
            return math.atan2(e[2] - q[2], e[1] - q[1])
    return None


def visible(L, i, role, view, max_dist=60.0):
    """(in_view, distance_m, bearing_deg) of `role` at frame i in camera `view`."""
    d = _frame_roles(L, i)
    o = d.get(role)
    if o is None:
        return False, None, None
    if view == 'cctv':
        cam = L.get('cameras', {}).get('cctv')
        if not cam:
            return False, None, None
        M = cam['world_to_camera']
        p = [sum(M[r][c] * v for c, v in enumerate((o[1], o[2], o[3], 1.0))) for r in range(3)]
        if not (0.5 < p[0] < max_dist):
            return False, round(math.hypot(*p), 1), None
        f, cx, cy, w, h = cam['K'][0][0], cam['K'][0][2], cam['K'][1][2], cam['width'], cam['height']
        u, v = f * p[1] / p[0] + cx, -f * p[2] / p[0] + cy
        bearing = math.degrees(math.atan2(p[1], p[0]))
        return (0.02 * w < u < 0.98 * w and 0.02 * h < v < 0.98 * h), round(p[0], 1), round(bearing, 1)
    e, hd = d.get('ego'), _ego_heading(L, i)
    if not e or hd is None:
        return False, None, None
    dx, dy = o[1] - e[1], o[2] - e[2]
    fw = dx * math.cos(hd) + dy * math.sin(hd)
    rt = -dx * math.sin(hd) + dy * math.cos(hd)
    b = math.degrees(math.atan2(rt, fw))
    half = L.get('cameras', {}).get('ego', {}).get('fov', 90.0) / 2.0
    return (fw > 1.0 and abs(b) < half * 0.95 and math.hypot(dx, dy) < max_dist), round(fw, 1), round(b, 1)


def roles(L):
    return sorted({r[0] for fr in L.get('tracks', [])[:1] for r in fr})


def pick_role(L, preferred):
    rs = roles(L)
    if preferred in rs:
        return preferred
    people = [r for r in rs if r != 'ego' and not any(p in r for p in PROP_ROLES)]
    return people[0] if people else (rs[0] if rs else None)


def window(L):
    s, e = L.get('anomaly_start_frame'), L.get('anomaly_end_frame')
    n = L.get('total_frames') or len(L.get('frame_labels', []))
    if s is None:
        return None, None, n
    return s, (e if e is not None else n - 1), n


def metrics(L, role, views):
    """Numbers the auditor and the acceptance gate use."""
    s, e, n = window(L)
    fps = 1.0 / L.get('sim_dt', 0.039) if L.get('sim_dt') else L.get('fps', 20)
    out = {'total_frames': n, 'anomaly_start_frame': s, 'anomaly_end_frame': e, 'main_role': role,
           'roles': roles(L), 'site': L.get('site'), 'weather': L.get('weather')}
    if s is None:
        out['note'] = 'no anomaly frames were marked (mark_start was never called)'
        return out
    out['anomaly_len_s'] = round((e - s + 1) / fps, 1)
    out['anomaly_start_s'] = round(s / fps, 1)
    for v in views:
        flags = [visible(L, i, role, v) for i in range(s, e + 1)]
        nvis = sum(1 for f in flags if f[0])
        first = next((s + k for k, f in enumerate(flags) if f[0]), None)
        out[v] = {'visible_s': round(nvis / fps, 1), 'visible_share': round(nvis / max(1, len(flags)), 2),
                  'first_visible_frame': first, 'at_start': {'dist_m': flags[0][1], 'bearing_deg': flags[0][2]}}
    return out


def sample_frames(L, role, view, k):
    """k frame indices across the anomaly window, restricted to frames where `role` is in view when possible,
    plus one context frame ~2 s before the anomaly."""
    s, e, n = window(L)
    if s is None:
        return []
    vis = [i for i in range(s, e + 1) if visible(L, i, role, view)[0]] or list(range(s, e + 1))
    if len(vis) <= k:
        picks = vis
    else:
        picks = [vis[round(j * (len(vis) - 1) / (k - 1))] for j in range(k)] if k > 1 else [vis[len(vis) // 2]]
    fps = 1.0 / L.get('sim_dt', 0.039)
    before = max(0, s - int(2 * fps))
    return sorted(set([before] + picks))


def extract(video, frames, out_dir, width=640, prefix='f'):
    """Extract the given frame indices from video as JPEGs; returns [(frame, path)]."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = []
    for f in frames:
        p = out_dir / f'{prefix}_{f:05d}.jpg'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(video), '-vf',
                        f'select=eq(n\\,{f}),scale={width}:-2', '-vsync', '0', '-frames:v', '1', '-q:v', '3', str(p)],
                       stdin=subprocess.DEVNULL, check=False)
        if p.exists():
            res.append((f, p))
    return res


def frame_caption(L, f, role, view):
    s, _, _ = window(L)
    fps = 1.0 / L.get('sim_dt', 0.039)
    rel = f'{(f - s) / fps:+.1f} s from anomaly start' if s is not None else f'frame {f}'
    vis, dist, b = visible(L, f, role, view)
    where = f'{role} {"in view" if vis else "NOT in view"}' + (f', {dist} m ahead, {b:+.0f} deg' if dist is not None and b is not None else '')
    return f'[{view} frame {f}, {rel}; {where}]'
