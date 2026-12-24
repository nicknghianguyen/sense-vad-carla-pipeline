"""Evidence for the auditor, from a rendered clip: per-frame visibility of the main actor in each camera (from the
labels.json tracks and camera parameters), frames sampled where the anomaly is actually on screen, and a compact
metrics dict. Frame indices are those of the trimmed video."""
import json
import math
import subprocess
from pathlib import Path

PROP_ROLES = ('bag', 'box', 'case', 'prop')


def load_labels(clip):
    L = json.loads((Path(clip) / 'labels.json').read_text())
    probe = Path(clip) / 'road_probe.json'
    if probe.exists():                                   # map ground truth (agentic/road_probe.py)
        L['road_probe'] = json.loads(probe.read_text())
    return L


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


CONTACT_FRAME = False         # cfg.contact_frame (set per run): sample the closest-approach frame too
SPEED_FROM_POSITIONS = False  # cfg.speed_from_positions (set per run): max_speed of kinematic actors from positions
CCTV_MAX_DIST = 60.0     # m; Config.cctv_max_dist_m overrides it per run (iteration 3: 40 m, ~27 px tall person)


def visible(L, i, role, view, max_dist=None):
    """(in_view, distance_m, bearing_deg) of `role` at frame i in camera `view`."""
    max_dist = CCTV_MAX_DIST if max_dist is None else max_dist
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
            return False, round(math.sqrt(sum(x * x for x in p)), 1), None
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


def road_axis(L, near=None):
    """Unit vector of the road direction: the ego's local heading where its route passes closest to `near` (x, y)
    (roads curve: Town10HD road 5), else its overall first-to-last direction."""
    T = L.get('tracks') or []
    E = [_frame_roles(L, i).get('ego') for i in range(len(T))]
    E = [e for e in E if e]
    if len(E) < 2:
        return None
    if near is not None:
        k = min(range(len(E)), key=lambda j: math.hypot(E[j][1] - near[0], E[j][2] - near[1]))
        a = next((E[j] for j in range(k, -1, -1) if math.hypot(E[j][1] - E[k][1], E[j][2] - E[k][2]) >= 4.0), E[0])
        b = next((E[j] for j in range(k, len(E)) if math.hypot(E[j][1] - E[k][1], E[j][2] - E[k][2]) >= 4.0), E[-1])
    else:
        a, b = E[0], E[-1]
    dx, dy = b[1] - a[1], b[2] - a[2]
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1.0 else None


def route_frame(L):
    """The ego's driven path as a polyline (it follows the road, curves included). Returns f(x, y) -> (s, lat):
    arc length along the path of the nearest point and signed lateral offset (+ = left of the ego's travel).
    "Across the road" motion is a change of lat; walking along a curved sidewalk keeps lat ~constant."""
    T = L.get('tracks') or []
    P = []
    for i in range(len(T)):
        e = _frame_roles(L, i).get('ego')
        if e and (abs(e[1]) + abs(e[2])) > 1e-3 and (not P or math.hypot(e[1] - P[-1][0], e[2] - P[-1][1]) >= 1.0):
            P.append((e[1], e[2]))
    if len(P) < 2:
        return None
    S = [0.0]
    for a, b in zip(P, P[1:]):
        S.append(S[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    def f(x, y):
        best = None
        for k, (a, b) in enumerate(zip(P, P[1:])):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            t = ((x - a[0]) * dx + (y - a[1]) * dy) / L2 if L2 > 0 else 0.0
            lo = -math.inf if k == 0 else 0.0                     # the end segments extend as straight lines:
            hi = math.inf if k == len(P) - 2 else 1.0              # actors beyond the ego's driven path
            t = max(lo, min(hi, t))
            qx, qy = a[0] + t * dx, a[1] + t * dy
            d2 = (x - qx) ** 2 + (y - qy) ** 2
            if best is None or d2 < best[0]:
                n = math.sqrt(L2) or 1.0
                lat = ((x - a[0]) * dy - (y - a[1]) * dx) / n * -1.0
                best = (d2, S[k] + t * n, lat)
        return best[1], best[2]
    return f


def motion_summary(L, role, every_s=2.0):
    """Where the main actor went, from the trigger (or the start) on: displacement along / across the road
    (+ across = to the ego's left) relative to its position at the trigger, and speed. Tells the feedback agent
    what actually happened even when no anomaly was labelled."""
    T = L.get('tracks') or []
    if not T or role is None:
        return []
    fps = 1.0 / L.get('sim_dt', 0.039)
    i0 = L.get('trigger_frame') or 0
    p0 = _frame_roles(L, min(i0, len(T) - 1)).get(role)
    if not p0:
        return []
    rf = route_frame(L)
    from .motion_checks import line_frame
    lf = line_frame(L, role, i0)                # an actor travelling along the road (lead car, cyclist) is measured
    if lf:                                      # about its own fitted line; others (crossers) about the ego route
        pts = [q for q in (_frame_roles(L, i).get(role) for i in range(i0, len(T))) if q]
        along = [lf(q[1], q[2])[0] for q in pts]
        across = [abs(lf(q[1], q[2])[1]) for q in pts]
        parallel = lf.ego_heading is not None and math.cos(lf.theta - lf.ego_heading) >= math.cos(math.radians(35))
        if parallel and max(along) - min(along) >= 5.0 and max(along) - min(along) > 3 * max(across):
            rf = lf
    s0, l0 = rf(p0[1], p0[2]) if rf else (0.0, 0.0)
    out = []
    for i in range(i0, len(T), max(1, int(every_s * fps))):
        p = _frame_roles(L, i).get(role)
        if not p:
            continue
        row = {'t_s': round((i - i0) / fps, 1), 'frame': i, 'speed': round(p[4], 1)}
        if rf:
            s1, l1 = rf(p[1], p[2])
            row.update(along_m=round(s1 - s0, 1), across_m=round(l1 - l0, 1))
        else:
            row.update(dx_m=round(p[1] - p0[1], 1), dy_m=round(p[2] - p0[2], 1))
        out.append(row)
    return out


def window(L):
    s, e = L.get('anomaly_start_frame'), L.get('anomaly_end_frame')
    n = L.get('total_frames') or len(L.get('frame_labels', []))
    if s is None:
        return None, None, n
    return s, (e if e is not None else n - 1), n


def lane_timeline(L):
    """{role: 'Sidewalk 0.0-8.6 s (0-26 m travelled); Driving 8.8-15.0 s (27-38 m travelled)'} from the map probe,
    after the trigger, ego excluded. Tells the feedback agent WHEN and after HOW FAR an actor left the intended surface
    (held-out set A, sidewalk_runner: three rounds moved the kerb offset while the runner actually ran past the end
    of the site's sampled sidewalk after ~30 m)."""
    pr = L.get('road_probe') or {}
    dt = L.get('sim_dt') or .039
    i0 = int(L.get('trigger_frame') or 0)
    out = {}
    for role, rows in (pr.get('roles') or {}).items():
        if role == 'ego':
            continue
        rows = [r for r in rows if r[0] >= i0]
        if not rows:
            continue
        path, prev, dist = {}, None, 0.0
        for i, q in _series(L, role):
            if q:
                if prev:
                    dist += math.sqrt((q[1] - prev[1]) ** 2 + (q[2] - prev[2]) ** 2)
                prev = q
            path[i] = dist
        near = lambda f: path.get(f, path[max((k for k in path if k <= f), default=min(path))] if path else 0.0)
        segs = []
        for r in rows:
            kind = r[1] or 'off-map'
            if segs and segs[-1][0] == kind:
                segs[-1][2] = r[0]
            else:
                segs.append([kind, r[0], r[0]])
        merged = []                                    # drop one-sample off-map blips at lane seams, then re-merge
        for sg in segs:
            if sg[0] == 'off-map' and sg[1] == sg[2] and merged:
                continue
            if merged and merged[-1][0] == sg[0]:
                merged[-1][2] = sg[2]
            else:
                merged.append(sg)
        segs = merged
        out[role] = '; '.join(f"{k} {(a - i0) * dt:.1f}-{(b - i0) * dt:.1f} s ({near(a):.0f}-{near(b):.0f} m travelled)"
                              for k, a, b in segs[:12])
    return out


def track_jumps(L, ratio, floor=8.0, with_still=False):
    """[(role, speed m/s, frame)] for one-frame moves faster than max(floor, ratio x the role's 95th-percentile
    speed) after the trigger, ego excluded. Physics actors cannot triple their usual speed within one tick; a
    set_transform jump can (iteration 5f braking: 0.78 m in 0.039 s = 19.9 m/s for a car doing 4.9 m/s)."""
    T = L.get('tracks') or []
    if not T or ratio <= 0:
        return []
    dt = L.get('sim_dt') or .039
    i0 = min(int(L.get('trigger_frame') or 0), len(T) - 1)
    roles = sorted({r[0] for fr in T for r in fr if isinstance(r, list) and r and r[0] != 'ego'})
    out = []
    for role in roles:
        prev, sp = None, []
        for i in range(i0, len(T)):
            q = _frame_roles(L, i).get(role)
            if not q or abs(q[1]) + abs(q[2]) < 1e-3:
                prev = None
                continue
            if prev is not None:
                sp.append((math.sqrt((q[1] - prev[1]) ** 2 + (q[2] - prev[2]) ** 2) / dt, i))
            prev = q
        if len(sp) < 10:
            continue
        s = sorted(v for v, _ in sp)
        lim = max(floor, ratio * s[int(.95 * (len(s) - 1))])
        v, i = max(sp)
        if v > lim:
            if with_still:
                k = [f for _, f in sp].index(i)
                still = 0
                while k - 1 - still >= 0 and sp[k - 1 - still][0] < .05:
                    still += 1
                out.append((role, round(v, 1), i, still))
            else:
                out.append((role, round(v, 1), i))
    return out


def metrics(L, role, views):
    """Numbers the auditor and the acceptance gate use."""
    s, e, n = window(L)
    fps = 1.0 / L.get('sim_dt', 0.039) if L.get('sim_dt') else L.get('fps', 20)
    out = {'total_frames': n, 'anomaly_start_frame': s, 'anomaly_end_frame': e, 'main_role': role,
           'roles': roles(L), 'site': L.get('site'), 'weather': L.get('weather')}
    out['main_actor_motion_after_trigger'] = motion_summary(L, role)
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
    if s is None:                            # nothing labelled: show what happened after the trigger instead
        s, e = min(L.get('trigger_frame') or n // 2, n - 1), n - 1
    vis = [i for i in range(s, e + 1) if visible(L, i, role, view)[0]] or list(range(s, e + 1))
    if len(vis) <= k:
        picks = vis
    else:
        picks = [vis[round(j * (len(vis) - 1) / (k - 1))] for j in range(k)] if k > 1 else [vis[len(vis) // 2]]
    fps = 1.0 / L.get('sim_dt', 0.039)
    before = max(0, s - int(2 * fps))
    if CONTACT_FRAME:
        # held-out set A robbery_snatch (v6 and v7): the snatch fell between the sampled frames and the judge marked
        # the rule "unclear"; add the frame where the main actor is closest to another tracked actor
        c = contact_frame(L, role, s, e)
        if c is not None and visible(L, c, role, view)[0] and all(abs(c - f) > 0.3 * fps for f in picks):
            picks.append(c)          # only an in-view contact is added: it can show the judge the event, never hide it
    return sorted(set([before] + picks))


def contact_frame(L, role, s, e, with_dist=False):
    best = None
    for i in range(s, e + 1):
        row = _frame_roles(L, i)
        p = row.get(role)
        if not p or abs(p[1]) + abs(p[2]) < 1e-3:
            continue
        for r, q in row.items():
            if r in (role, 'ego') or abs(q[1]) + abs(q[2]) < 1e-3 or str(
                    (L.get('actor_types') or {}).get(r, '')).startswith('static.'):    # carried props are always close
                continue
            d = math.sqrt((p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2)
            if best is None or d < best[0]:
                best = (d, i, r)
    if with_dist:
        return best
    return best[1] if best else None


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
    trig = L.get('trigger_frame')
    rel = (f'{(f - s) / fps:+.1f} s from anomaly start' if s is not None else
           f'{(f - trig) / fps:+.1f} s from the scene trigger (no anomaly was labelled)' if trig is not None else f'frame {f}')
    vis, dist, b = visible(L, f, role, view)
    where = f'{role} {"in view" if vis else "NOT in view"}' + (f', {dist} m ahead, {b:+.0f} deg' if dist is not None and b is not None else '')
    return f'[{view} frame {f}, {rel}; {where}]'


# ── pixel position of the main actor (for a marker box and a zoom crop) ──

def image_box(L, i, role, view):
    """(u, v, h_px) of `role`'s body centre / height in the `view` image at frame i, or None if not in front."""
    d = _frame_roles(L, i)
    o = d.get(role)
    cam = L.get('cameras', {}).get(view)
    if o is None or not cam:
        return None
    f, cx, cy = cam['K'][0][0], cam['K'][0][2], cam['K'][1][2]
    if view == 'cctv':
        M = cam['world_to_camera']
        p = [sum(M[r][c] * v for c, v in enumerate((o[1], o[2], o[3], 1.0))) for r in range(3)]
        if p[0] < 0.5:
            return None
        return f * p[1] / p[0] + cx, -f * p[2] / p[0] + cy, f * 1.8 / p[0]
    vis, fw, b = visible(L, i, role, view)              # dashcam: moving camera, bearing-based approximation
    e = d.get('ego')
    if fw is None or b is None or fw < 1.0 or not e:
        return None
    dz = (o[3] - e[3]) - 1.7 + 0.9                        # body centre relative to the 1.7 m dashcam
    return cx + f * math.tan(math.radians(b)), cy - f * dz / fw + f * math.tan(math.radians(5.0)), f * 1.8 / fw


def extract_marked(video, frames, out_dir, L, role, view, width=640, zoom=448, prefix='f', strip_s=0.0):
    """Per frame: the full image (downscaled) with a red box on `role`, and a zoom crop around it.
    strip_s > 0: the zoom is a strip of the SAME crop window at f, f+strip_s, f+2*strip_s (left to right), the red
    box fixed where the actor was at f, so standing still vs moving is visible (stills cannot show a stop).
    Returns [(frame, full_path, zoom_path or None)]."""
    fps = 1.0 / L.get('sim_dt', 0.039)
    last = (L.get('total_frames') or len(L.get('tracks') or []) or 1) - 1
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = L.get('cameras', {}).get(view, {})
    W, H = int(cam.get('width', 1280)), int(cam.get('height', 720))
    res = []
    for fr in frames:
        full, zp = out_dir / f'{prefix}_{fr:05d}.jpg', out_dir / f'{prefix}_{fr:05d}_zoom.jpg'
        box = image_box(L, fr, role, view)
        if box and 0 <= box[0] < W and 0 <= box[1] < H:
            u, v, h = box
            h = max(24.0, min(h, H * 0.9))
            bw, bh = int(max(14, h * 0.55)), int(h * 1.15)
            if L.get('actor_types', {}).get(role, '').startswith('vehicle.'):
                bw = int(min(W * .9, max(28, h * 2.8)))
            bx, by = int(min(max(0, u - bw / 2), W - bw)), int(min(max(0, v - bh / 2), H - bh))
            cs = int(min(H, max(160, h * 3.0)))           # square crop, ~3 body heights
            zx, zy = int(min(max(0, u - cs / 2), W - cs)), int(min(max(0, v - cs / 2), H - cs))
            fc = (f'[0:v]select=eq(n\\,{fr}),split=2[a][b];'
                  f'[a]drawbox=x={bx}:y={by}:w={bw}:h={bh}:color=red@0.9:t=3,scale={width}:-2[full];'
                  f'[b]crop={cs}:{cs}:{zx}:{zy},drawbox=x={bx - zx}:y={by - zy}:w={bw}:h={bh}:color=red@0.9:t=2,'
                  f'scale={zoom}:{zoom}[zoom]')
            if strip_s > 0:
                k = max(1, int(round(strip_s * fps)))
                f0 = min(fr, max(0, last - 2 * k))
                sel = '+'.join(f'eq(n\\,{x})' for x in (f0, f0 + k, f0 + 2 * k))
                fc = (f'[0:v]split=2[a][b];[a]select=eq(n\\,{fr}),'
                      f'drawbox=x={bx}:y={by}:w={bw}:h={bh}:color=red@0.9:t=3,scale={width}:-2[full];'
                      f'[b]select={sel},crop={cs}:{cs}:{zx}:{zy},'
                      f'drawbox=x={bx - zx}:y={by - zy}:w={bw}:h={bh}:color=red@0.9:t=2,'
                      f'scale={zoom // 2 * 2}:{zoom // 2 * 2},tile=3x1:padding=6:color=white[zoom]')
            cmd = ['ffmpeg', '-v', 'error', '-y', '-i', str(video), '-filter_complex', fc,
                   '-map', '[full]', '-frames:v', '1', '-q:v', '3', str(full),
                   '-map', '[zoom]', '-frames:v', '1', '-q:v', '3', str(zp)]
        else:
            zp = None
            cmd = ['ffmpeg', '-v', 'error', '-y', '-i', str(video), '-vf', f'select=eq(n\\,{fr}),scale={width}:-2',
                   '-frames:v', '1', '-q:v', '3', str(full)]
        subprocess.run(cmd, stdin=subprocess.DEVNULL, check=False)
        if full.exists():
            res.append((fr, full, zp if zp and Path(zp).exists() else None))
    return res


# ── checkable success criteria (written by the scene creator, evaluated on the simulator tracks) ──

CHECK_METRICS = {
    'in_road_s': 'seconds role spends inside a traffic lane (map ground truth; kerb/shoulder strip not counted)',
    'crossed_road': '1 if role goes from one side of the road (sidewalk / kerb strip) through a traffic lane to the opposite side, else 0',
    'max_across_m': 'approximate: largest sideways displacement (m) of role relative to the ego\'s route; prefer in_road_s / crossed_road',
    'final_across_m': 'sideways displacement across the road (absolute, m) of role at the end of the clip',
    'max_along_m': 'largest displacement along the road (absolute, m) of role after the trigger',
    'max_speed': 'highest speed (m/s) of role after the trigger',
    'max_drop_m': 'largest drop (m) of role\'s height below its height at the trigger: ~0.7+ when a person falls / lies down',
    'down_s': 'longest continuous time (s) role stays >= 0.5 m below its height at the trigger (fallen / lying down)',
    'min_gap_m': 'smallest distance (m) between role and other after the trigger',
    'final_gap_m': 'distance (m) between role and other at the end of the clip',
    'visible_s': 'seconds role is inside the judged camera view after the trigger',
}
from .motion_checks import METRICS as MOTION_METRICS
CHECK_METRICS.update(MOTION_METRICS)


OPS = {'>=': lambda x, v: x >= v, '<=': lambda x, v: x <= v, '>': lambda x, v: x > v, '<': lambda x, v: x < v,
       '==': lambda x, v: abs(x - v) < 1e-6}


def _series(L, role, every=1):
    T = L.get('tracks') or []
    i0 = min(L.get('trigger_frame') or 0, max(0, len(T) - 1))
    out = []
    for i in range(i0, len(T), every):
        q = _frame_roles(L, i).get(role)
        out.append((i, q if q and (abs(q[1]) + abs(q[2])) > 1e-3 else None))   # (0,0,0) = actor gone / not placed
    return out


def eval_check(L, chk, view):
    """chk = {metric, role, [other], op, value}. Returns (ok, measured, message)."""
    m, role, op, val = chk.get('metric'), chk.get('role'), chk.get('op', '>='), float(chk.get('value', 0))
    if op not in OPS:
        return False, None, f'unknown op {op}'
    if m not in CHECK_METRICS:
        return False, None, f'unknown metric {m}'
    if m in MOTION_METRICS:
        from .motion_checks import evaluate
        x, reason = evaluate(L, role, m)
        if x is None:
            return False, None, f'{m}({role}): {reason}'
        return OPS[op](x, val), round(x, 3), f'{m}({role}) = {x:.3f}, need {op} {val}'
    if m in ('in_road_s', 'crossed_road'):
        pr = L.get('road_probe')
        if not pr:
            return False, None, f'{m} needs the map probe (road_probe.json), which is missing'
        i0 = L.get('trigger_frame') or 0
        rows = [r for r in pr['roles'].get(role, []) if r[0] >= i0]
        if not rows:
            return False, None, f'role {role!r} has no map samples (roles: {sorted(pr["roles"])})'
        if m == 'in_road_s':
            x = sum(1 for r in rows if r[4] == 'road') * pr['every'] * L.get('sim_dt', 0.039)
        else:
            # side of the road = sign of the lane id on a sidewalk or the kerb/shoulder strip (Town03/05 walkers end
            # on the far shoulder); crossed = later on the opposite side of the same road, having been in a lane
            sides = [(r[2], r[3] > 0, r[0]) for r in rows if r[1] in ('Sidewalk', 'Shoulder')]
            road_f = [r[0] for r in rows if r[4] == 'road']
            x = float(any(a[0] == b[0] and a[1] != b[1] and any(a[2] < f < b[2] for f in road_f)
                          for k, a in enumerate(sides) for b in sides[k + 1:]))
        return OPS[op](x, val), round(x, 2), f'{m}({role}) = {x:.2f}, need {op} {val}'
    S = [(i, p) for i, p in _series(L, role) if p]
    if not S:
        return False, None, f'role {role!r} is not tracked (roles: {roles(L)})'
    p0, rf = S[0][1], route_frame(L)
    if rf:
        s0, l0 = rf(p0[1], p0[2])
        sl = [rf(p[1], p[2]) for _, p in S]
        acr = [abs(l - l0) for _, l in sl]
        alg = [abs(s_ - s0) for s_, _ in sl]
    else:
        ax = road_axis(L, near=(p0[1], p0[2])) or (1.0, 0.0)
        acr = [abs(-(p[1] - p0[1]) * ax[1] + (p[2] - p0[2]) * ax[0]) for _, p in S]
        alg = [abs((p[1] - p0[1]) * ax[0] + (p[2] - p0[2]) * ax[1]) for _, p in S]
    fps = 1.0 / L.get('sim_dt', 0.039)
    if m == 'max_across_m':
        x = max(acr)
    elif m == 'final_across_m':
        x = acr[-1]
    elif m == 'max_along_m':
        x = max(alg)
    elif m == 'down_s':
        run = best = 0
        for _, p in S:
            run = run + 1 if p0[3] - p[3] >= 0.5 else 0
            best = max(best, run)
        x = best / fps
    elif m == 'max_drop_m':
        x = max(p0[3] - p[3] for _, p in S)
    elif m == 'max_speed':
        x = max(p[4] for _, p in S)
        if SPEED_FROM_POSITIONS and x < 0.05 and len(S) > 1:
            # set_transform / kinematic actors report zero velocity (held-out set A, throwing_object: a thrown briefcase
            # read 0.00 m/s); use the position-derived speed over 0.5 s windows instead (no single-frame jumps)
            lag = max(1, round(.5 * fps))
            x = max((math.sqrt((S[k][1][1] - S[k - lag][1][1]) ** 2 + (S[k][1][2] - S[k - lag][1][2]) ** 2)
                     / ((S[k][0] - S[k - lag][0]) / fps) for k in range(lag, len(S))), default=0.0)
    elif m == 'visible_s':
        x = sum(1 for i, _ in S if visible(L, i, role, view)[0]) / fps
    else:                                                  # min_gap_m / final_gap_m
        other = chk.get('other')
        gaps = [math.hypot(p[1] - q[1], p[2] - q[2]) for (i, p) in S
                for q in [_frame_roles(L, i).get(other)] if q]
        if not gaps:
            return False, None, f'other role {other!r} is not tracked'
        x = min(gaps) if m == 'min_gap_m' else gaps[-1]
    ok = OPS[op](x, val)
    return ok, round(x, 2), f"{m}({role}{', ' + chk['other'] if m.endswith('gap_m') else ''}) = {x:.2f}, need {op} {val}"


def eval_checks(L, checks, variant, view):
    out = []
    for c in checks or []:
        if c.get('variant', 'anomaly') != variant:
            continue
        ok, x, msg = eval_check(L, c, view)
        out.append({'check': c, 'ok': ok, 'measured': x, 'message': msg})
    return out
