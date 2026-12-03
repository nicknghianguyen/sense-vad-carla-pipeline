"""Group of cars: AV fleet stuck in a dead-end street (CARLA 0.9.16).

Story (anomaly)
  A two-lane street (site chosen per seed: Town01/02/03/10HD) is closed near its far end by street barriers,
  cones and warning signs. A stream of AVs (random models and colours) is routed into it one by one.
  They queue up to the barrier, the queue fills the inbound lane, later AVs creep down the oncoming lane,
  and the front cars try K-turns that keep getting aborted -> the street is gridlocked.
  The ego car is the 4th AV: its dashcam (pygame live view) shows the queue forming and being boxed in.

Nominal twin
  Same street, closure, fleet, release times and ego. Fleet AVs drive past the junction to other roads;
  only the ego enters, finds the closure, makes a clean 3-point turn and drives out.

Labels
  anomaly_start_frame = first frame with >= 3 AVs inside the dead-end and speed < 0.5 m/s; ends at clip end.

Run
  python av_dead_end.py --seed 0 --variant anomaly
  python av_dead_end.py --seed 0 --variant nominal --view both --no-display
  python av_dead_end.py --preview          # stills every 2 s to <out>/av_dead_end/preview/
  python av_dead_end.py --list-sites       # candidate two-lane streets in the loaded map

Known limitations
  CARLA has no Waymo model: the fleet uses random CARLA car models and colours (per seed).
  The dead-end is built from props, because no stock map has a real cul-de-sac.
"""

import math
import random
import sys
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_utils as su  # noqa: E402

su.add_agents_path()
from agents.navigation.basic_agent import BasicAgent  # noqa: E402
from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402

SCENE = 'av_dead_end'
SITES = {
    # road id, inbound lane (traffic enters the street in +s direction for lane -1, from a junction at s=0).
    # Candidates from an offline scan of every town's .xodr (two-lane two-way, 45-95 m, sidewalks, junction entry).
    'town02_road1': dict(town='Town02', road=1, in_lane=-1, out_lane=1),
    'town01_road3': dict(town='Town01', road=3, in_lane=-1, out_lane=1),
    # ignore_lights: the approach crosses busy 4-way signals; with the 1/3 light cycle (green 3.3 s) only ~2 cars
    # pass per green, so the fleet + ego never reached the street within the clip
    'town03_road19': dict(town='Town03', road=19, in_lane=-1, out_lane=1, ignore_lights=True),
    'town04_road29': dict(town='Town04', road=29, in_lane=-1, out_lane=1),
    # cctv_side=0: camera over the road centreline (gantry); both sidewalks have tree canopies at 8 m here
    'town10hd_road12': dict(town='Town10HD_Opt', road=12, in_lane=-1, out_lane=1, cctv_side=0),
}
CAR_GAP = 7.0          # queue spacing, centre to centre (m)
CLOSURE_MARGIN = 5.0   # barrier distance from the far end of the road (m)
EGO_RANK = 3           # ego is the 4th AV to enter
MAX_STEER_DEG = 40.0   # as in ../cardirection.ipynb


# ── Street geometry ──────────────────────────────────────────────────────────

class Street:
    def __init__(self, cmap, site):
        r, li, lo = site['road'], site['in_lane'], site['out_lane']
        length = max(w.s for w in cmap.generate_waypoints(1.0) if w.road_id == r and w.lane_id == li)
        self.length = length
        s_end = length - CLOSURE_MARGIN
        ss = [s for s in frange(1.0, s_end - 2.0, 1.0)]
        self.in_line = [cmap.get_waypoint_xodr(r, li, s).transform.location for s in ss]
        self.out_line = [cmap.get_waypoint_xodr(r, lo, s).transform.location for s in ss]   # toward closure
        self.entrance_wp = cmap.get_waypoint_xodr(r, li, 1.0)
        self.closure_in = cmap.get_waypoint_xodr(r, li, s_end).transform
        self.closure_out = cmap.get_waypoint_xodr(r, lo, s_end).transform
        # centreline with LOCAL frames, so curved streets (e.g. Town03 road 23) work too
        self.centre = [mid(a, b) for a, b in zip(self.in_line, self.out_line)]
        self.axes, self.normals, self.s_cum = [], [], [0.0]
        for k, s in enumerate(ss):
            f = cmap.get_waypoint_xodr(r, li, s).transform.get_forward_vector()
            self.axes.append(carla.Vector3D(f.x, f.y, 0.0))                       # entrance -> closure
            self.normals.append(su.unit2d(self.out_line[k], self.in_line[k]))   # out lane -> in lane
            if k:
                self.s_cum.append(self.s_cum[-1] + su.dist2d(self.centre[k - 1], self.centre[k]))
        self.axis0, self.normal0, self.center0 = self.axes[0], self.normals[0], self.centre[0]  # at the entrance
        fc = self.closure_in.get_forward_vector()
        self.axis_c = carla.Vector3D(fc.x, fc.y, 0.0)                                       # at the closure
        self.normal_c = su.unit2d(self.closure_out.location, self.closure_in.location)
        self.span = self.s_cum[-1] + su.dist2d(self.centre[-1], mid(self.closure_in.location, self.closure_out.location))
        self.half_width = self.entrance_wp.lane_width + 0.3
        self.exit_yaw_c = math.degrees(math.atan2(-self.axis_c.y, -self.axis_c.x))

    def _near(self, p):
        return min(range(len(self.centre)), key=lambda k: su.dist2d(self.centre[k], p))

    def along(self, p):
        k = self._near(p)
        c, a = self.centre[k], self.axes[k]
        return self.s_cum[k] + (p.x - c.x) * a.x + (p.y - c.y) * a.y

    def lateral(self, p):
        k = self._near(p)
        c, n = self.centre[k], self.normals[k]
        return (p.x - c.x) * n.x + (p.y - c.y) * n.y

    def exit_yaw_at(self, p):
        a = self.axes[self._near(p)]
        return math.degrees(math.atan2(-a.y, -a.x))

    def inside(self, p):
        return (-1.0 <= self.along(p) <= self.span + 1.0 and abs(self.lateral(p)) <= self.half_width + 0.5
                and su.dist2d(self.centre[self._near(p)], p) < self.half_width + 3.0)


def frange(a, b, step):
    x = a
    while x <= b:
        yield x
        x += step


def mid(a, b):
    return carla.Location((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2)


def yaw_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


# ── Low-level controllers ────────────────────────────────────────────────────

def gap_ahead(v, others, lat_tol=2.2):
    """Distance (centre to centre) to the nearest obstacle ahead in v's lane corridor."""
    tf = v.get_transform()
    f = tf.get_forward_vector()
    best = 1e9
    for o in others:
        dx, dy = o.x - tf.location.x, o.y - tf.location.y
        al = dx * f.x + dy * f.y
        lat = -dx * f.y + dy * f.x
        if al > 0.5 and abs(lat) < lat_tol:
            best = min(best, al)
    return best


def speed_control(v, desired):
    s = su.speed(v)
    if desired < 0.1:
        return 0.0, 1.0
    if s < desired:
        return min(0.75, 0.3 + 0.3 * (desired - s)), 0.0
    return 0.0, min(1.0, 0.3 * (s - desired))


def follow_line(v, pts, target, obstacles):
    """Pure pursuit along a polyline (steer as in ../cardirection.ipynb get_angle), stopping behind
    obstacles and at the end of the line. Returns current speed."""
    tf = v.get_transform()
    loc = tf.location
    i = min(range(len(pts)), key=lambda k: su.dist2d(pts[k], loc))
    tgt = pts[min(i + 5, len(pts) - 1)]
    f = tf.get_forward_vector()
    dx, dy = tgt.x - loc.x, tgt.y - loc.y
    ang = math.degrees(math.atan2(f.x * dy - f.y * dx, f.x * dx + f.y * dy))
    steer = max(-1.0, min(1.0, ang / MAX_STEER_DEG))
    gap = gap_ahead(v, obstacles)
    desired = min(target, max(0.0, (gap - CAR_GAP) * 0.8), max(0.0, su.dist2d(loc, pts[-1]) - 0.5) * 0.8)
    thr, brk = speed_control(v, desired)
    v.apply_control(carla.VehicleControl(throttle=thr, steer=steer, brake=brk))
    return su.speed(v)


class KTurn:
    """Scripted multi-point turn toward the local exit direction (street.exit_yaw_at). Each move is aborted when the nose/tail gets
    close to an obstacle or the kerb, so in a packed street it degenerates into short jerky moves."""

    def __init__(self, v, street, fps, max_moves):
        self.v, self.st, self.fps, self.max_moves = v, street, fps, max_moves
        self.fwd = True
        self.moves = 0
        self.t = 0
        self.pause = int(0.5 * fps)

    def step(self, obstacles):
        v, st = self.v, self.st
        tf = v.get_transform()
        if abs(yaw_diff(tf.rotation.yaw, st.exit_yaw_at(tf.location))) < 25.0:
            return 'done'
        if self.moves >= self.max_moves:
            v.apply_control(carla.VehicleControl(brake=1.0))
            return 'stuck'
        if self.pause > 0:
            self.pause -= 1
            v.apply_control(carla.VehicleControl(brake=1.0))
            return 'turning'
        f = tf.get_forward_vector()
        sgn = 1.0 if self.fwd else -1.0
        tip = carla.Location(tf.location.x + sgn * 2.4 * f.x, tf.location.y + sgn * 2.4 * f.y)
        blocked = any(su.dist2d(tip, o) < r for o, r in obstacles)
        lat = st.lateral(tip)
        edge = abs(lat) > st.half_width - 0.4 and self.t > 0.3 * self.fps
        if (blocked and self.t > 0.2 * self.fps) or edge or self.t > 3.5 * self.fps:
            self.fwd = not self.fwd
            self.moves += 1
            self.t = 0
            self.pause = int(0.5 * self.fps)
            v.apply_control(carla.VehicleControl(brake=1.0))
            return 'turning'
        # right-hand traffic: the exit lane is on the left -> forward steers left, reverse steers right
        steer = -1.0 if self.fwd else 1.0
        # closed-loop crawl speed (~1.3 m/s): a fixed throttle barely moves heavy models (e.g. nissan.patrol_2021)
        spd = su.speed(v)
        thr = min(0.85, max(0.25, 0.45 + 0.6 * (1.3 - spd)))
        brk = 0.3 if spd > 2.2 else 0.0
        v.apply_control(carla.VehicleControl(throttle=thr if not brk else 0.0, brake=brk, steer=steer,
                                             reverse=not self.fwd))
        self.t += 1
        return 'turning'


# ── Fleet member ─────────────────────────────────────────────────────────────

class AV:
    def __init__(self, idx, rank, is_ego, release_tick, speed_kmh):
        self.idx, self.rank, self.is_ego = idx, rank, is_ego
        self.release_tick = release_tick
        self.speed_kmh = speed_kmh
        self.actor = None
        self.agent = None
        self.state = 'waiting'   # waiting|approach|creep|queued|kturn|stuck|exit|leave|done
        self.line = None
        self.kturn = None
        self.queued_since = None
        self.spawn_tick = -1


def hazards(v, on=True):
    st = carla.VehicleLightState.NONE
    if on:
        st = carla.VehicleLightState(carla.VehicleLightState.LeftBlinker | carla.VehicleLightState.RightBlinker
                                     | carla.VehicleLightState.Position)
    v.set_light_state(st)


def list_sites(world):
    cmap = world.get_map()
    roads = {}
    for w in cmap.generate_waypoints(2.0):
        if w.lane_type == carla.LaneType.Driving and not w.is_junction:
            roads.setdefault(w.road_id, {}).setdefault(w.lane_id, []).append(w)
    print(f'Two-lane two-way streets 30-90 m in {cmap.name}:')
    for r, lanes in sorted(roads.items()):
        if {-1, 1} <= set(lanes) and len(lanes) == 2:
            L = max(w.s for w in lanes[-1])
            if 30 <= L <= 90:
                m = sorted(lanes[-1], key=lambda w: w.s)[len(lanes[-1]) // 2].transform.location
                print(f'  road {r:4d}  len {L:5.1f} m  mid ({m.x:.1f}, {m.y:.1f})')


def main():
    ap = su.base_argparser(SCENE, duration=80)   # simulated s (lights are obeyed now)
    ap.add_argument('--site', default='random', choices=['random'] + list(SITES),
                    help='random = chosen from the seed (same for both variants)')
    ap.add_argument('--list-sites', action='store_true')
    ap.add_argument('--bg-walkers', type=int, default=10)
    args = ap.parse_args()
    if args.site == 'random':
        args.site = random.Random(args.seed * 1009 + 17).choice(sorted(SITES))
    site = SITES[args.site]
    args.town = site['town']
    rng = random.Random(args.seed)

    client, world = su.connect(args)
    if args.list_sites:
        list_sites(world)
        return
    cmap = world.get_map()
    st = Street(cmap, site)
    lib = world.get_blueprint_library()
    out_dir = su.run_dir(args, SCENE)
    fps = 1.0 / args.sim_dt          # ticks per SIMULATED second (video plays at args.fps)
    n_frames = int(args.duration * fps)

    # ── randomisation (identical for both variants of a seed) ──
    capacity = int(st.span // CAR_GAP) - 1   # keep the street mouth free so overflow cars can enter the oncoming lane
    n_av = rng.randint(capacity + 2, capacity + 6)
    base_kmh = rng.uniform(22, 28)
    gaps_pre = [rng.uniform(2.0, 3.0) for _ in range(EGO_RANK)]
    gaps_post = [rng.uniform(1.5, 3.5) for _ in range(n_av)]
    weather, weather_p = su.pick_weather(world, rng, args.weather)
    # mixed fleet: every AV (ego included) gets its own random car model + colour
    car_pool = sorted([b.id for b in lib.filter('vehicle.*')
                       if b.get_attribute('base_type').as_str() == 'car'
                       and b.get_attribute('number_of_wheels').as_int() == 4
                       and 'police' not in b.id], key=str)     # police cars would add an unintended cue
    looks = [(rng.choice(car_pool), '%d,%d,%d' % (rng.randint(10, 245), rng.randint(10, 245), rng.randint(10, 245)))
             for _ in range(n_av)]
    kturn_moves = rng.randint(3, 5)
    print(f'[{SCENE}] seed={args.seed} variant={args.variant} site={args.site} n_av={n_av} '
          f'capacity={capacity} weather={weather}')

    with su.SyncSession(client, world, args) as sess:
        grp = GlobalRoutePlanner(cmap, 2.0)

        # ── closure: barriers across both lanes + cones + signs ──
        cl_mid = mid(st.closure_in.location, st.closure_out.location)
        bar_yaw = st.closure_in.rotation.yaw + 90.0
        props = []
        for k in range(-2, 3):
            p = carla.Location(cl_mid.x + st.normal_c.x * k * 1.9 + st.axis_c.x * 2.0,
                               cl_mid.y + st.normal_c.y * k * 1.9 + st.axis_c.y * 2.0, cl_mid.z + 0.1)
            props.append(world.try_spawn_actor(lib.find('static.prop.streetbarrier'),
                                               carla.Transform(p, carla.Rotation(yaw=bar_yaw))))
        for k in (-1.5, -0.5, 0.5, 1.5):
            p = carla.Location(cl_mid.x + st.normal_c.x * k * 2.0, cl_mid.y + st.normal_c.y * k * 2.0, cl_mid.z + 0.1)
            props.append(world.try_spawn_actor(lib.find('static.prop.constructioncone'), carla.Transform(p)))
        for k, bp in ((-1.0, 'static.prop.warningconstruction'), (1.0, 'static.prop.trafficwarning')):
            p = carla.Location(cl_mid.x + st.normal_c.x * k * 2.0 + st.axis_c.x * 4.0,
                               cl_mid.y + st.normal_c.y * k * 2.0 + st.axis_c.y * 4.0, cl_mid.z + 0.1)
            props.append(world.try_spawn_actor(lib.find(bp), carla.Transform(p, carla.Rotation(yaw=st.exit_yaw_c))))
        sess.register(*[p for p in props if p])
        prop_locs = [p.get_location() for p in props if p]

        # ── spawn geometry: AVs spawn 45 m upstream, ego 55 m behind that ──
        src_wp = st.entrance_wp.previous(45.0)[0]
        ego_wp = src_wp.previous(55.0)[0]
        entry_target = cmap.get_waypoint_xodr(site['road'], site['in_lane'], 6.0).transform.location

        def spawn_av(tf, idx):
            model, color = looks[idx]
            bp = lib.find(model)
            if bp.has_attribute('color'):
                bp.set_attribute('color', color)
            bp.set_attribute('role_name', 'hero' if idx == EGO_RANK else 'av')
            tf = carla.Transform(tf.location + carla.Location(z=0.5), tf.rotation)
            v = world.try_spawn_actor(bp, tf)
            if v is not None:
                su.lights_for(v, weather_p)
            return v

        # nominal destinations: through the same junction but not into the closed street
        def pass_by_destination():
            sps = cmap.get_spawn_points()
            rng2 = random.Random(args.seed * 7919 + 1)
            rng2.shuffle(sps)
            for sp in sps:
                route = grp.trace_route(src_wp.transform.location, sp.location)
                roads = {w.road_id for w, _ in route}
                near = min(su.dist2d(w.transform.location, st.entrance_wp.transform.location) for w, _ in route)
                if site['road'] not in roads and near < 25.0 and len(route) > 40:
                    return sp.location
            # no silent fallback: a fallback route can enter the closed street and spoil the nominal twin
            raise RuntimeError(f'site {args.site}: no pass-by route from the approach lane avoids road {site["road"]}')
        pass_dest = pass_by_destination() if args.variant == 'nominal' else None

        # ── fleet schedule (ticks) ──
        avs = []
        t = 0.0
        for r in range(EGO_RANK):
            avs.append(AV(r, r, False, int(t * fps), base_kmh * rng.uniform(0.9, 1.1)))
            t += gaps_pre[r]
        ego = AV(EGO_RANK, EGO_RANK, True, 0, base_kmh)
        avs.append(ego)
        for r in range(EGO_RANK + 1, n_av):
            avs.append(AV(r, r, False, None, base_kmh * rng.uniform(0.9, 1.1)))   # released after ego passes

        ego.actor = sess.register(spawn_av(ego_wp.transform, ego.idx))
        if ego.actor is None:
            raise RuntimeError('ego could not be spawned at ' + str(ego_wp.transform))

        # ── background + cameras ──
        su.spawn_background(sess, rng, n_walkers=args.bg_walkers, n_vehicles=0)
        side = site.get('cctv_side', 1) * (st.half_width + 3.0)
        cam_loc = carla.Location(st.center0.x - st.axis0.x * 8.0 + st.normal0.x * side,
                                 st.center0.y - st.axis0.y * 8.0 + st.normal0.y * side,
                                 st.center0.z + 8.0)
        cctv_tf = carla.Transform(cam_loc, su.look_at(cam_loc, cl_mid))
        live = su.add_views(sess, ego.actor, cctv_tf)
        world.tick()

        state = {'post_release_next': None, 'anomaly_start': None, 'max_stopped': 0}
        tracks = []

        # 2026-10-21: BasicAgent / follow_line ignore pedestrians - a background walker crossing the road was run
        # over (test anomaly_013); every AV now brakes for a walker in its path, and walker hits are counted
        walker_hits, sensors = [], []

        def on_collision(ev):
            if ev.other_actor is not None and ev.other_actor.type_id.startswith('walker.'):
                walker_hits.append((ev.frame, ev.actor.id, ev.other_actor.id))

        def attach_collision(v):
            s = world.spawn_actor(lib.find('sensor.other.collision'), carla.Transform(), attach_to=v)
            sess.register(s)
            sensors.append(s)
            s.listen(on_collision)

        def walker_in_path(v, walkers, ahead=7.0, half=1.6):
            tf = v.get_transform()
            f = tf.get_forward_vector()
            sp = su.speed(v)
            if sp < 0.2:
                return False
            vel = v.get_velocity()
            sign = 1.0 if vel.x * f.x + vel.y * f.y >= 0 else -1.0     # reversing (K-turn): look behind
            for w in walkers:
                dx, dy = w.x - tf.location.x, w.y - tf.location.y
                al, lat = sign * (dx * f.x + dy * f.y), -dx * f.y + dy * f.x
                if 0.0 < al < ahead + 1.5 * sp and abs(lat) < half:
                    return True
            return False

        attach_collision(ego.actor)

        def obstacles_for(av):
            locs = [o.actor.get_location() for o in avs if o.actor is not None and o is not av]
            return locs + prop_locs

        def step(i):
            walkers = [w.get_location() for w in world.get_actors().filter('walker.pedestrian.*')]
            # releases
            if state['post_release_next'] is None and su.dist2d(ego.actor.get_location(), src_wp.transform.location) < 8.0:
                state['post_release_next'] = i + int(2.0 * fps)
            for av in avs:
                if av.actor is not None or av.is_ego:
                    continue
                due = av.release_tick
                if due is None:
                    if state['post_release_next'] is None or i < state['post_release_next']:
                        continue
                elif i < due:
                    continue
                av.actor = spawn_av(src_wp.transform, av.idx)
                if av.actor is not None:
                    av.spawn_tick = i
                    sess.register(av.actor)
                    attach_collision(av.actor)
                    if due is None:
                        state['post_release_next'] = i + int(gaps_post[av.rank] * fps)
                break   # at most one spawn per tick (same spawn spot)

            for av in avs:
                v = av.actor
                if v is None:
                    continue
                if av.state == 'waiting':
                    # the actor's location is only valid after one tick; planning before that routes from (0,0,0)
                    if i <= av.spawn_tick:
                        continue
                    av.agent = BasicAgent(v, target_speed=av.speed_kmh,
                                          opt_dict={'ignore_stop_signs': True, 'dt': args.sim_dt,
                                                    'ignore_traffic_lights': site.get('ignore_lights', False)},
                                          map_inst=cmap, grp_inst=grp)
                    av.agent.follow_speed_limits(False)
                    enters = args.variant == 'anomaly' or av.is_ego
                    av.agent.set_destination(entry_target if enters else pass_dest)
                    av.state = 'approach' if enters else 'leave'
                    continue
                if av.state in ('approach', 'leave', 'exit_agent'):
                    v.apply_control(av.agent.run_step())
                    d_entry = su.dist2d(v.get_location(), entry_target)
                    # overflow cars leave the agent early: BasicAgent would wait forever behind the queue tail
                    # agent.done() too: BasicAgent can finish a few metres short of the target and would brake forever
                    if av.state == 'approach' and (d_entry < 4.0 or av.agent.done()
                                                   or (av.rank >= capacity and d_entry < 14.0)):
                        av.state = 'creep'
                        av.line = st.in_line if av.rank < capacity else st.out_line
                    elif av.state != 'approach' and av.agent.done():
                        v.apply_control(carla.VehicleControl(brake=1.0))
                    continue
                obs = obstacles_for(av)
                if av.state in ('creep', 'queued'):
                    # only obstacles on this car's side of the street (overflow cars pass the queue)
                    side = 1.0 if av.line is st.in_line else -1.0
                    lane_obs = [o for o in obs if not st.inside(o) or st.lateral(o) * side > -0.5]
                    s = follow_line(v, av.line, av.speed_kmh / 3.6 * 0.6, lane_obs)
                    if s < 0.3 and i > 0:
                        if av.state == 'creep':
                            av.state, av.queued_since = 'queued', i
                            if args.variant == 'anomaly':
                                hazards(v)
                        deep = st.along(v.get_location()) > 0.6 * st.span
                        front_of_lane = av.rank in (0, capacity) and deep
                        alone = args.variant == 'nominal'
                        if (front_of_lane or alone) and av.queued_since is not None \
                                and i - av.queued_since > int((1.5 if alone else 3.0) * fps):
                            av.state = 'kturn'
                            av.kturn = KTurn(v, st, fps, max_moves=(10 if alone else kturn_moves))
                    elif av.state == 'queued' and s > 0.8:
                        av.state = 'creep'
                elif av.state == 'kturn':
                    obs_r = [(o, 3.0) for o in obs[:len(obs) - len(prop_locs)]] + [(o, 1.3) for o in prop_locs]
                    r = av.kturn.step(obs_r)
                    if r == 'done':
                        av.state, av.line = 'exit', list(reversed(st.out_line))
                    elif r == 'stuck':
                        av.state = 'stuck'
                        hazards(v)
                elif av.state == 'exit':
                    follow_line(v, av.line, 5.0, obs)
                    if su.dist2d(v.get_location(), av.line[-1]) < 4.0:
                        av.state = 'exit_agent'
                        av.agent = BasicAgent(v, target_speed=av.speed_kmh,
                                              opt_dict={'dt': args.sim_dt,
                                                        'ignore_traffic_lights': site.get('ignore_lights', False)},
                                              map_inst=cmap, grp_inst=grp)
                        av.agent.set_destination(src_wp.previous(80.0)[0].transform.location)
                elif av.state == 'stuck':
                    v.apply_control(carla.VehicleControl(brake=1.0))

            for av in avs:        # last control wins: brake for a pedestrian in the path (any state)
                if av.actor is not None and av.state != 'waiting' and walker_in_path(av.actor, walkers):
                    c = av.actor.get_control()
                    av.actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=c.steer,
                                                                reverse=c.reverse))

            # label metric + tracks
            stopped = sum(1 for av in avs if av.actor is not None and st.inside(av.actor.get_location())
                          and su.speed(av.actor) < 0.5)
            state['max_stopped'] = max(state['max_stopped'], stopped)
            if args.variant == 'anomaly' and state['anomaly_start'] is None and stopped >= 3:
                state['anomaly_start'] = i
            row = []
            for av in avs:
                if av.actor is not None:
                    tf = av.actor.get_transform()
                    row.append([av.idx, int(av.is_ego), round(tf.location.x, 2), round(tf.location.y, 2),
                                round(tf.rotation.yaw, 1), round(su.speed(av.actor), 2), av.state])
            tracks.append(row)
            return f'{args.variant} t={i / fps:5.1f}s  ego={ego.state}  stopped_in_dead_end={stopped}'

        n = su.record_loop(sess, args, out_dir, n_frames, step, f'{SCENE} [{args.variant}] seed {args.seed}')
        for s in sensors:     # stop listening before the session destroys them (else the process aborts at exit)
            s.stop()
        cam_meta = {name: su.camera_meta(c, args) for name, (c, _) in sess.cameras.items()}

    if args.preview:
        print(f'[preview] stills in {out_dir}')
        return
    start = state['anomaly_start']
    meta = {
        'scene': SCENE, 'category': 'group_of_cars.stuck_in_dead_end', 'variant': args.variant,
        'seed': args.seed, 'town': args.town, 'site': args.site, 'weather': weather, **su.timing_meta(args),
        'red_light_scale': args.red_scale, 'fleet': [{'idx': k, 'model': m, 'color': c} for k, (m, c) in enumerate(looks)],
        'views': list(cam_meta), 'cameras': cam_meta,
        'ego_camera_mount': {'x': su.EGO_CAM.location.x, 'z': su.EGO_CAM.location.z,
                             'pitch': su.EGO_CAM.rotation.pitch},
        'n_av': n_av, 'capacity_inbound_lane': capacity, 'max_stopped_inside': state['max_stopped'],
        'walker_collisions': len({h[2] for h in walker_hits}),
        'description': ('AV fleet (mixed models) routed into a street closed by barriers; queue fills both lanes and '
                        'turnaround attempts fail (gridlock)') if args.variant == 'anomaly' else
                       ('AV fleet passes the closed street; only the ego enters, turns around and leaves'),
        'track_columns': ['av_idx', 'is_ego', 'x', 'y', 'yaw', 'speed_mps', 'state'],
    }
    p = su.write_labels(out_dir, meta, n, start, n - 1 if start is not None else None, tracks)
    print(f'[{SCENE}] wrote {n} frames, anomaly_start={start}, labels -> {p}')


if __name__ == '__main__':
    main()
