"""Trajectory checks independent of an LLM's scene interpretation.

Speeds are measured from XY positions, including physics-disabled scripted actors.
Stops must follow at least 2 m of post-trigger displacement; missing frames break
the interval. Lane tests fail closed without map evidence. No render-time control.
"""
import math

METRICS = {
    'stop_after_motion_s': 'longest continuous XY stop (<0.2 m/s) after >=2m post-trigger displacement',
    'stopped_in_driving_lane_s': 'same continuous stop, restricted to Driving lane map samples',
    'xy_max_speed': 'maximum XY position-derived speed after trigger (m/s)',
    'braking_time_s': 'seconds to stop from 90% of prior peak speed; needs prior >=2 m/s and a >=3 s stop',
    'lateral_span_m': 'full lateral range (m) about a smooth curve (quadratic) fitted to the actor\'s own post-trigger '
                      'path, so a gentle road bend does not count as sideways motion',
    'lateral_reversals': 'number of lateral direction reversals with >=0.5m excursion (suppresses jitter)',
    'forward_progress_m': 'signed progress (m) along that fitted line, + = the ego\'s direction of travel',
    'starts_on_sidewalk': '1 if the first recorded map sample is Sidewalk, else 0',
    'sidewalk_share': 'fraction of post-trigger map samples on Sidewalk (unknown samples count against it)',
    'ahead_same_lane_at_trigger': '1 if main actor is ahead of ego and on the same Driving road/lane at trigger',
    'ahead_same_lane_at_onset': '1 if main actor is >2 m ahead of ego in the ego\'s Driving lane at the anomaly start '
                                '(nominal: at the key moment)',
    'is_bicycle': '1 if recorded actor blueprint is one of the three CARLA bicycle types',
    'is_passenger_car': '1 if actor blueprint is a passenger-car id (not bike/motorcycle/truck/van)',
}
BIKES = {'vehicle.bh.crossbike', 'vehicle.diamondback.century', 'vehicle.gazelle.omafiets'}


def _data(L, role):
    cache = L.setdefault('_motion_check_cache', {})
    if role in cache:
        return cache[role]
    dt = float(L.get('sim_dt', .039))
    rows = [{r[0]: r for r in row} for row in L.get('tracks', [])]
    start = int(L.get('trigger_frame') or 0)
    points = [row.get(role) for row in rows]
    origin = next((p for p in points[start:] if p), None)
    result = []
    for i in range(start, len(rows)):
        p = points[i]
        prev = points[i-1] if i > start else None
        speed = math.hypot(p[1]-prev[1], p[2]-prev[2])/dt if p and prev else None
        disp = math.hypot(p[1]-origin[1], p[2]-origin[2]) if p and origin else 0
        result.append((i, speed, disp, None))
    cache[role] = result
    return result


def line_frame(L, role, start=None):
    """f(x, y) -> (along, lat) about a straight line fitted (least squares, principal axis) to the actor's own
    post-trigger XY path, + along = the ego's heading at the trigger. The ego-route polyline is not used here: an
    actor that rides on after the ego turns off is projected onto the turn and its along-road travel reads as
    lateral offset (iteration 2: a ~1.4 m weave measured as 14 m). Assumes a straight road over the window."""
    from .evidence import _ego_heading, _frame_roles
    T = L.get('tracks') or []
    start = int(L.get('trigger_frame') or 0) if start is None else start
    pts = [p for p in (_frame_roles(L, i).get(role) for i in range(start, len(T))) if p and abs(p[1]) + abs(p[2]) > 1e-3]
    if len(pts) < 2:
        return None
    mx, my = sum(p[1] for p in pts) / len(pts), sum(p[2] for p in pts) / len(pts)
    sxx = sum((p[1] - mx) ** 2 for p in pts); syy = sum((p[2] - my) ** 2 for p in pts)
    sxy = sum((p[1] - mx) * (p[2] - my) for p in pts)
    h = _ego_heading(L, min(start, len(T) - 1))
    if sxx + syy < 1.0:                                    # (nearly) stationary: no axis of its own
        if h is None:
            return None
        th = h
    else:
        th = 0.5 * math.atan2(2 * sxy, sxx - syy)
        ref = h if h is not None else math.atan2(pts[-1][2] - pts[0][2], pts[-1][1] - pts[0][1])
        if math.cos(th - ref) < 0:
            th += math.pi
    c, sn = math.cos(th), math.sin(th)

    def f(x, y):
        return (x - mx) * c + (y - my) * sn, -(x - mx) * sn + (y - my) * c
    f.theta, f.ego_heading = th, h
    return f


def detrend_bend(sl, min_extent=10.0):
    """[(along, lat)] -> lat minus a least-squares quadratic in along. The line frame assumes a straight road; on a
    gently curving road a rider holding the lane centre bows ~0.3-0.5 m off the fitted line (iteration 5d Town10HD
    road 5: a 12 deg bend read as 0.93 m for a nominal ride measured 0.09 m off the CARLA lane centre). A quadratic
    absorbs one bend but not a weave with >= 2 reversals (checked against the lane centre: anomaly 1.12 m -> 1.06 m).
    Skipped when the path is too short along the road to fit a curve."""
    a = [x for x, _ in sl]
    if len(sl) < 5 or max(a) - min(a) < min_extent:
        return sl
    n = len(sl); m = sum(a) / n; u = [x - m for x in a]; y = [l for _, l in sl]
    S = [sum(v ** k for v in u) for k in range(5)]
    B = [sum(y[i] * u[i] ** k for i in range(n)) for k in range(3)]
    A = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]]
    def det(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    D = det(A)
    if abs(D) < 1e-12:
        return sl
    c = [det([[B[r] if j == k else A[r][j] for j in range(3)] for r in range(3)]) / D for k in range(3)]
    return [(x, l - (c[0] + c[1] * v + c[2] * v * v)) for (x, l), v in zip(sl, u)]


def _same_lane_ahead(L, role, frame):
    """1.0/0.0 at `frame`: both on a Driving lane, role > 2 m ahead along the ego heading and either on the same
    road/lane id or within half a lane (1.75 m) of the ego's line (road ids change at segment/junction seams)."""
    from .evidence import _ego_heading, _frame_roles
    lane, ego = _lane_samples(L, role), _lane_samples(L, 'ego')
    if not lane or not ego:
        return None, 'missing map samples for ' + (role if not lane else 'ego')
    T = L.get('tracks') or []
    if frame is None or frame >= len(T):
        return None, 'reference frame outside clip'
    a = min(lane, key=lambda r: abs(r[0] - frame)); e = min(ego, key=lambda r: abs(r[0] - frame))
    row = _frame_roles(L, frame); p, q = row.get(role), row.get('ego'); h = _ego_heading(L, frame)
    if not p or not q or h is None:
        return None, 'missing heading or actor'
    dx, dy = p[1] - q[1], p[2] - q[2]
    ahead = dx * math.cos(h) + dy * math.sin(h)
    side = -dx * math.sin(h) + dy * math.cos(h)
    same = a[2:4] == e[2:4] or abs(side) <= 1.75
    return float(a[1] == e[1] == 'Driving' and same and ahead > 2), ''


def _lane_samples(L, role):
    return (L.get('road_probe') or {}).get('roles', {}).get(role, [])


def evaluate(L, role, metric):
    """Return value, failure reason. None is missing evidence, never a pass."""
    if metric in ('is_bicycle', 'is_passenger_car'):
        actor = L.get('actor_types', {}).get(role)
        if not actor:
            return None, 'missing --actor-manifest evidence'
        if metric == 'is_bicycle':
            return float(actor in BIKES), ''
        excluded = ('bike', 'bicycle', 'century', 'omafiets', 'vespa', 'yamaha', 'harley', 'kawasaki',
                    'carlacola', 'cybertruck', 'firetruck', 'sprinter', 'ambulance', 't2', 'hgv', 'bus')
        return float(actor.startswith('vehicle.') and not any(x in actor for x in excluded)), ''
    lane = _lane_samples(L, role)
    start = int(L.get('trigger_frame') or 0)
    if metric == 'ahead_same_lane_at_onset':
        ref = L.get('anomaly_start_frame')
        if ref is None:
            kt = L.get('key_moment_s')
            ref = None if kt is None else start + int(round(float(kt) / float(L.get('sim_dt', .039))))
        return _same_lane_ahead(L, role, ref)
    if metric in ('starts_on_sidewalk', 'sidewalk_share', 'ahead_same_lane_at_trigger', 'stopped_in_driving_lane_s'):
        if not lane:
            return None, 'missing map samples for ' + role
    if metric == 'starts_on_sidewalk':
        return float(lane[0][1] == 'Sidewalk'), ''
    if metric == 'sidewalk_share':
        after = [r for r in lane if r[0] >= start]
        return (sum(r[1] == 'Sidewalk' for r in after)/len(after), '') if after else (None, 'no post-trigger samples')
    if metric == 'ahead_same_lane_at_trigger':
        ego = _lane_samples(L, 'ego')
        if not ego:
            return None, 'missing ego map samples'
        a = min(lane, key=lambda r: abs(r[0]-start)); e = min(ego,key=lambda r: abs(r[0]-start))
        from .evidence import _ego_heading
        rows = L.get('tracks', [])
        if start >= len(rows): return None, 'trigger outside clip'
        row = {r[0]: r for r in rows[start]}; p,q = row.get(role), row.get('ego')
        h = _ego_heading(L, start)
        if not p or not q or h is None: return None, 'missing heading or actor'
        ahead = (p[1]-q[1])*math.cos(h) + (p[2]-q[2])*math.sin(h)
        return float(a[1] == e[1] == 'Driving' and a[2:4] == e[2:4] and ahead > 2), ''
    data = _data(L, role)
    speed = [s for _,s,_,_ in data if s is not None]
    if not speed:
        return None, 'missing contiguous trajectory for ' + role
    if metric == 'xy_max_speed': return max(speed), ''
    if metric in ('stop_after_motion_s', 'stopped_in_driving_lane_s', 'braking_time_s'):
        dt = L.get('sim_dt', .039)
        every = (L.get('road_probe') or {}).get('every', 5)
        lm = {r[0]: r[1] for r in lane}
        longest = run = 0
        runs = []
        for j,(i,s,d,_) in enumerate(data):
            valid = s is not None and s < .2 and d >= 2
            if metric == 'stopped_in_driving_lane_s':
                valid = valid and lm.get(i//every*every) == 'Driving'
            if valid:
                run += 1; longest = max(longest,run)
            else:
                if run: runs.append((j-run,j,run*dt))
                run = 0
        if run: runs.append((len(data)-run,len(data),run*dt))
        if metric != 'braking_time_s': return longest*dt, ''
        for first,_,duration in runs:
            prior = [(j,r[1]) for j,r in enumerate(data[:first]) if r[1] is not None]
            peak = max((v for _,v in prior), default=0)
            if duration >= 3 and peak >= 2:
                j = max(j for j,v in prior if v >= .9*peak)
                return (first-j)*dt, ''
        return None, 'no >=3s stop following >=2m/s motion'
    lf = line_frame(L, role)
    if lf is None: return None, 'no trajectory/heading for road-relative motion'
    T = L.get('tracks') or []
    from .evidence import _frame_roles
    sl = [lf(p[1], p[2]) for p in (_frame_roles(L, i).get(role) for i in range(start, len(T)))
          if p and abs(p[1]) + abs(p[2]) > 1e-3]
    if not sl: return None, 'no post-trigger samples'
    if metric in ('lateral_span_m', 'lateral_reversals'): sl = detrend_bend(sl)
    if metric == 'lateral_span_m': return max(l for _,l in sl)-min(l for _,l in sl), ''
    if metric == 'forward_progress_m': return sl[-1][0]-sl[0][0], ''
    if metric == 'lateral_reversals':
        anchor = extreme = sl[0][1]; direction = count = 0
        for _,v in sl[1:]:
            if not direction:
                if abs(v-anchor) >= .5: direction = 1 if v > anchor else -1; extreme = v
            elif (v-extreme)*direction >= 0:
                extreme = v
            elif (extreme-v)*direction >= .5:
                count += 1; direction *= -1; extreme = v
        return count, ''
    return None, 'unknown motion metric'
