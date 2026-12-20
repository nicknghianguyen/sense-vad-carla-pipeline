"""kit.py: shared choreography toolkit + scene runner for the ported phase-1 scenarios (CARLA 0.9.16).

A class script only describes its actors and timeline:

    class UnattendedBag(kit.Scene):
        NAME, CATEGORY = 'unattended_bag', 'unattended_bag'
        WEATHERS = [...5 names...]          # seed % 5 -> weather; seed % 5 -> site (5 towns)
        def setup(self): ...               # spawn actors around self.site
        def update(self, i, t): ...        # t = ticks since the trigger (None before); see Scene.key()
    if __name__ == '__main__':
        kit.run(UnattendedBag)

kit.run() handles everything else: CLI, site + weather per seed, SyncSession, the ego (dashcam, approach ->
slows to 2/3 speed past the event, brakes for people in front), background walkers/traffic, CCTV, recording, labels.
Both variants share every random draw; only Scene.update() branches on self.anomaly.

Sources the helpers were lifted from (phase-1 notebooks, not included):
  prop in hand ............... People and Bag/ped-bag-scenario*, nominal_bag/scenario_ped_with_bag
                               (body-frame hand: 0.9.16 bones are a static pose, see docs/LESSONS.md)
  prop handover (theft) ...... People and Bag/ped-bag-scenario-3
  prop on bike rack .......... nominal_bag/bike_normal (offset now in the bike's frame, not world axes)
  carry a person ............. child-abduction-scene
  drunk sway ................. single-ped/ped, bike-bag/scenario3
  crowd layouts / scatter .... ped-scenario/scenario5, 6, 6-2
  fall ....................... replaces carla.WalkerBoneControl (removed in 0.9.16) used by car-person/*, single-ped/ped
"""

import inspect
import math
import random
import sys
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_utils as su  # noqa: E402

su.add_agents_path()
from agents.navigation.basic_agent import BasicAgent  # noqa: E402

# Sidewalk sites (offline .xodr scan + validated with child_chase_game): lane with a right-hand sidewalk.
# left_ok: the far-side sidewalk is usable for events (phase 2 samples): Town10HD road 5 curves so the far side
# never sits in the windshield view; on Town01 road 1 cars queue in the oncoming lane in front of it.
SIDEWALK_SITES = {
    'town01_road1': dict(town='Town01', road=1, lane=-1, left_ok=False, walk_w=(2.2, 3.7)),
    'town02_road7': dict(town='Town02', road=7, lane=-1, left_ok=True, walk_w=(3.4, 3.4)),
    'town03_road3': dict(town='Town03', road=3, lane=-1, left_ok=True, walk_w=(1.9, 1.9)),
    'town05_road24': dict(town='Town05', road=24, lane=-1, left_ok=True, walk_w=(1.6, 1.3)),
    'town10hd_road5': dict(town='Town10HD_Opt', road=5, lane=-1, left_ok=False, walk_w=(1.9, 3.4)),
}
# walk_w (right, left): depth from the kerb (m) of the clear walkway (2026-10-20 knee-high ray scan, <10 % of 1 m
# steps blocked). Beyond it lie cafe tables, planters, fences and walls (Town10HD's 6 m sidewalk is clear only
# 0.7-1.9 m from the kerb); walking lines (follow) are kept inside it - chases used to swerve into the clutter and
# get stuck there.
SITE_ORDER = ['town10hd_road5', 'town01_road1', 'town02_road7', 'town03_road3', 'town05_road24']

# Police skins (identified visually from the walker contact sheet; see docs/LESSONS.md)
POLICE_IDS = ['walker.pedestrian.0030', 'walker.pedestrian.0032']   # cap + dark uniform (portrait sheet)


# ── small geometry helpers ───────────────────────────────────────────────────

def offset(loc, vec, d):
    return carla.Location(loc.x + vec.x * d, loc.y + vec.y * d, loc.z)


def sidewalk_of(wp):
    r = wp.get_right_lane()
    while r is not None and r.lane_type != carla.LaneType.Sidewalk:
        r = r.get_right_lane()
    return r


def opposite_lane(wl):
    """First driving lane of the other direction, left of the ego-direction lane wl."""
    o = wl.get_left_lane()
    while o is not None and not (o.lane_type == carla.LaneType.Driving and o.lane_id * wl.lane_id < 0):
        o = o.get_left_lane() if o.lane_id * wl.lane_id > 0 else o.get_right_lane()
    return o


def far_kerb_lane(wl):
    """Outermost driving lane of the other direction (the one next to the far-side kerb), or None."""
    o = opposite_lane(wl)
    if o is None:
        return None
    r = o.get_right_lane()
    while r is not None and r.lane_type == carla.LaneType.Driving and r.lane_id * o.lane_id > 0:
        o, r = r, r.get_right_lane()
    return o


def rel_to_world(tf, x=0.0, y=0.0, z=0.0):
    """Point given in an actor's local frame (x fwd, y right, z up) -> world Location."""
    return tf.transform(carla.Location(x=x, y=y, z=z))


def yaw_of(v):
    return math.degrees(math.atan2(v.y, v.x))


class SidewalkSite:
    """Frame along a road: `axis` = ego driving direction, `to_road` = sidewalk -> road, origin on the kerb
    at s_mid. at(a, d): a metres along the road, d metres from the kerb (+ street / - sidewalk).
    side 'right' = the sidewalk next to the ego lane; 'left' = the sidewalk across the road (phase 2), so every
    kerb-relative choreography can also play out on the far side."""
    mirrored = False

    def __init__(self, cmap, site, s_mid, road_len=None, side='right'):
        self.side = side
        self.cmap, self.road = cmap, site['road']
        self.road_len = road_len or max(w.s for w in cmap.generate_waypoints(1.0)
                                        if w.road_id == self.road and w.lane_id == site['lane'])
        self.s_mid = min(s_mid, 0.7 * self.road_len)
        lane = cmap.get_waypoint_xodr(self.road, site['lane'], self.s_mid)
        r = lane.get_right_lane()                         # rightmost driving lane (multi-lane roads)
        while r is not None and r.lane_type == carla.LaneType.Driving and r.lane_id * lane.lane_id > 0:
            lane, r = r, r.get_right_lane()
        self.lane = lane
        self.ego_lane = lane.lane_id
        kerb_lane = lane if side == 'right' else far_kerb_lane(lane)
        self.sw = sidewalk_of(kerb_lane) if kerb_lane is not None else None
        if self.sw is None:
            raise ValueError(f'no {side} sidewalk at road {self.road} s={self.s_mid:.1f}')
        f = lane.transform.get_forward_vector()
        self.axis = carla.Vector3D(f.x, f.y, 0.0)
        self.to_road = su.unit2d(self.sw.transform.location, kerb_lane.transform.location)
        self.kerb = offset(self.sw.transform.location, self.to_road, self.sw.lane_width / 2.0)
        self.sw_width = self.sw.lane_width
        self.walk_w = min(self.sw_width, site.get('walk_w', (self.sw_width, self.sw_width))[side == 'left'])
        self.lane_width = lane.lane_width
        self.ground_z = self.sw.transform.location.z
        # kerb-to-kerb width (pedestrians crossing the whole street)
        other = far_kerb_lane(lane) if side == 'right' else lane
        osw = sidewalk_of(other) if other is not None else None
        if osw is not None:
            ok = offset(osw.transform.location, su.unit2d(osw.transform.location, other.transform.location),
                        osw.lane_width / 2.0)
            self.road_width = abs((ok.x - self.kerb.x) * self.to_road.x + (ok.y - self.kerb.y) * self.to_road.y)
        else:
            self.road_width = 2 * lane.lane_width
        # first oncoming driving lane (for traffic toward the ego)
        o = lane.get_left_lane()
        while o is not None and not (o.lane_type == carla.LaneType.Driving and o.lane_id * lane.lane_id < 0):
            o = o.get_left_lane() if o.lane_id * lane.lane_id > 0 else o.get_right_lane()
        self.opp_lane = o.lane_id if o is not None else None

        # samples every 1 m along the ego lane (s increases with the ego's travel for lane < 0), each with its own
        # kerb point and local frame, so curved roads (e.g. Town10HD road 5) work: a straight frame drifted off
        # the sidewalk ~10 m from the centre and walkers got stuck
        self.samples = []                                  # (a, kerb, axis, to_road)
        for k in range(-60, 61):
            s_k = self.s_mid + k
            if not (0.3 <= s_k <= self.road_len - 0.3):
                continue
            wl = cmap.get_waypoint_xodr(self.road, self.ego_lane, s_k)
            kl = (wl if side == 'right' else far_kerb_lane(wl)) if wl is not None else None
            sw = sidewalk_of(kl) if kl is not None else None
            if sw is None:
                continue
            fk = wl.transform.get_forward_vector()
            tr = su.unit2d(sw.transform.location, kl.transform.location)
            self.samples.append((float(k), offset(sw.transform.location, tr, sw.lane_width / 2.0),
                                 carla.Vector3D(fk.x, fk.y, 0.0), tr))

    def _frame(self, a):
        """Kerb point + local axis/normal at along-distance a (straight extrapolation past the road ends)."""
        sm = self.samples
        if a <= sm[0][0]:
            a0, kerb, ax, tr = sm[0]
            return offset(kerb, ax, a - a0), ax, tr
        if a >= sm[-1][0]:
            a0, kerb, ax, tr = sm[-1]
            return offset(kerb, ax, a - a0), ax, tr
        k = min(range(len(sm)), key=lambda j: abs(sm[j][0] - a))
        a0, kerb, ax, tr = sm[k]
        return offset(kerb, ax, a - a0), ax, tr

    def _nearest(self, p):
        return min(self.samples, key=lambda smp: su.dist2d(smp[1], p))

    def at(self, a, d, z=0.0):
        kerb, _, tr = self._frame(a)
        q = offset(kerb, tr, d)
        q.z = self.ground_z + z
        return q

    def along(self, p):
        a0, kerb, ax, _ = self._nearest(p)
        return a0 + (p.x - kerb.x) * ax.x + (p.y - kerb.y) * ax.y

    def kerb_dist(self, p):
        _, kerb, _, tr = self._nearest(p)
        return (p.x - kerb.x) * tr.x + (p.y - kerb.y) * tr.y

    def axis_at(self, p):
        return self._nearest(p)[2]

    def to_road_at(self, p):
        return self._nearest(p)[3]

    def follow(self, p, sign, d, ahead=2.0):
        """Unit direction for a walker at p moving along the road (sign +1 = ego's heading, -1 = toward the ego)
        while converging on the line d metres from the kerb (kept inside the clear walkway, walk_w)."""
        return su.unit2d(p, self.at(self.along(p) + sign * ahead, max(d, -self.walk_w)))

    def lane_point(self, a, lane_id=None):
        s = max(0.5, min(self.road_len - 0.5, self.s_mid + a))
        return self.cmap.get_waypoint_xodr(self.road, lane_id or self.ego_lane, s)

    def centre(self):
        return self.at(0.0, -1.2)

    def cctv_transform(self, a0=0.0):
        cam = offset(self.at(a0, 0.0), self.to_road, 2 * self.lane_width + 3.0)
        cam = offset(cam, self.axis, -6.0)
        cam.z = self.ground_z + 6.0
        return carla.Transform(cam, su.look_at(cam, self.at(a0 + 2.0, -1.0)))


class MirroredSite:
    """Phase 2: the same site with the along-axis reversed about `pivot` (a -> 2*pivot - a). A scene written as
    "people walk toward the ego (-axis)" then plays out walking away from it (+axis), and a cyclist riding with
    the ego rides toward it; everything kerb-relative is unchanged. Raw lane/road attributes pass through, so
    scenes that place traffic by OpenDRIVE s (collision car, oncoming cyclist) must not be mirrored."""
    mirrored = True

    def __init__(self, real, pivot=4.0):
        self.real, self.pivot = real, pivot
        self.axis = carla.Vector3D(-real.axis.x, -real.axis.y, 0.0)

    def __getattr__(self, name):
        return getattr(self.real, name)

    def _m(self, a):
        return 2.0 * self.pivot - a

    def at(self, a, d, z=0.0):
        return self.real.at(self._m(a), d, z)

    def along(self, p):
        return self._m(self.real.along(p))

    def axis_at(self, p):
        ax = self.real.axis_at(p)
        return carla.Vector3D(-ax.x, -ax.y, 0.0)

    def follow(self, p, sign, d, ahead=2.0):
        return self.real.follow(p, -sign, d, ahead)

    def lane_point(self, a, lane_id=None):
        return self.real.lane_point(self._m(a), lane_id)

    def centre(self):
        return self.at(0.0, -1.2)

    def cctv_transform(self, a0=0.0):
        return self.real.cctv_transform(self._m(a0))


class ShiftedSite:
    """A site frame moved `da` metres along the road (multi_scene: a second event on the same sidewalk)."""
    mirrored = False

    def __init__(self, base, da):
        self.base, self.da = base, da

    def __getattr__(self, name):
        return getattr(self.base, name)

    def at(self, a, d, z=0.0):
        return self.base.at(a + self.da, d, z)

    def along(self, p):
        return self.base.along(p) - self.da

    def lane_point(self, a, lane_id=None):
        return self.base.lane_point(a + self.da, lane_id)

    def centre(self):
        return self.at(0.0, -1.2)

    def cctv_transform(self, a0=0.0):
        return self.base.cctv_transform(a0 + self.da)


# ── context passed to scenes ─────────────────────────────────────────────────

class Ctx:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def ticks(self, seconds):
        return int(round(seconds * self.fps))


class SubCtx:
    """Context of one component of a composite scene: its own site view, everything else (session, rng, ...)
    read live from the parent context (the session is attached after the scenes are built)."""

    def __init__(self, parent, site):
        self.__dict__['parent'], self.__dict__['site'] = parent, site

    def __getattr__(self, name):
        return getattr(self.parent, name)

    def ticks(self, seconds):
        return self.parent.ticks(seconds)


# ── ego car ──────────────────────────────────────────────────────────────────

def car_pool(world):
    return sorted(b.id for b in world.get_blueprint_library().filter('vehicle.*')
                  if su.base_type(b) == 'car'
                  and b.get_attribute('number_of_wheels').as_int() == 4 and 'police' not in b.id)


def find_stop(site, stop_back, max_angle=25.0):
    """Distance behind the site centre where the ego should stop so the event is within max_angle of its heading
    (and >= 9 m away). Returns (back_m, angle_deg); angle > max_angle means no such spot on this stretch."""
    target = site.at(1.0, -1.2)
    best = (stop_back, 999.0)
    for back in [stop_back + 0.5 * k for k in range(0, 61)]:
        tf = site.lane_point(-back).transform
        f = tf.get_forward_vector()
        dx, dy = target.x - tf.location.x, target.y - tf.location.y
        ang = abs(math.degrees(math.atan2(f.x * dy - f.y * dx, f.x * dx + f.y * dy)))
        if math.hypot(dx, dy) >= 9.0 and ang < best[1]:
            best = (back, ang)
            if ang <= max_angle:
                break
    return best


class EgoCar:
    """Dashcam car that drives past the event at reduced speed instead of parking in front of it:
    cruise -> from `SLOW_START` m before the site centre, `SLOW_FACTOR` (2/3) of the cruise speed -> back to cruise
    once `PASS` m past the centre. No scripted stops: it brakes only for a hazard actor in its corridor
    (BasicAgent ignores walkers and bikes), e.g. a person lying in the lane.
    Phase 2 history (docs/LESSONS.md): parked ~18 s (phase 1) -> crawled at 0.45-2.4 m/s (too slow) -> this."""
    SLOW_START = 25.0       # m before the site centre where the ego slows down
    PASS = 4.0              # m past the site centre where it speeds up again
    SLOW_FACTOR = 2.0 / 3.0 # speed near the event, as a fraction of the cruise speed (user, 2026-10-16)
    VIEW_BACK = 8.0         # (meta only) closest point before the site with the event inside the dashcam view
    VIEW_ANGLE = 38.0

    def __init__(self, ctx, stop_back=10.0):
        self.ctx = ctx
        site, rng, world = ctx.real_site, ctx.rng, ctx.world      # the real (unmirrored) frame
        self.model = rng.choice(car_pool(world))
        self.model = getattr(ctx.args, 'ego_model', None) or self.model    # override after the draw: same RNG stream
        self.color = '%d,%d,%d' % (rng.randint(10, 245), rng.randint(10, 245), rng.randint(10, 245))
        self.kmh = rng.uniform(18.0, 24.0)
        self.slow_factor = self.SLOW_FACTOR
        start = ctx.cmap.get_waypoint_xodr(site.road, site.ego_lane, 1.0).previous(45.0)[0]
        # View end: walk back along the lane until the site centre is inside the dashcam view (on curved roads such
        # as Town10HD road 5 a fixed distance left it ~70 deg to the side, outside the 90 deg FOV).
        back, self.view_angle = find_stop(site, max(self.VIEW_BACK, stop_back - 4.0), self.VIEW_ANGLE)
        self.stop_back = back
        self.view_a = -back
        self.leave_loc = site.lane_point(site.road_len).next(40.0)[0].transform.location
        bp = world.get_blueprint_library().find(self.model)
        if bp.has_attribute('color'):
            bp.set_attribute('color', self.color)
        bp.set_attribute('role_name', 'hero')
        self.actor = world.try_spawn_actor(
            bp, carla.Transform(start.transform.location + carla.Location(z=0.5), start.transform.rotation))
        if self.actor is None:
            raise RuntimeError('ego could not be spawned at ' + str(start.transform.location))
        ctx.sess.register(self.actor)
        su.lights_for(self.actor, ctx.weather_p, getattr(ctx.args, 'headlights', 'auto'))
        self.agent = None
        self.state = 'approach'

    def start(self):
        """Call after one world.tick(): the actor location is (0,0,0) before that."""
        kw = {'map_inst': self.ctx.cmap} if 'map_inst' in inspect.signature(BasicAgent.__init__).parameters else {}
        self.agent = BasicAgent(self.actor, target_speed=self.kmh, opt_dict={'dt': self.ctx.args.sim_dt},
                                **kw)                   # map_inst: CARLA >= 0.9.13 agents
        self.agent.follow_speed_limits(False)
        self.agent.set_destination(self.leave_loc)      # one route through the site; speed does the rest
        self._init_route()

    def blocked(self, actors, ahead=14.0):
        tf = self.actor.get_transform()
        f = tf.get_forward_vector()
        for a in actors:
            if a is None:
                continue
            k = a.get_location()
            dx, dy = k.x - tf.location.x, k.y - tf.location.y
            al, lat = dx * f.x + dy * f.y, -dx * f.y + dy * f.x
            if 0.0 < al < ahead and abs(lat) < 1.7:     # 2.2 caught people on the sidewalk edge
                return True
        return False

    # ── route-based timing (phase 2): distances are measured along the ego's own planned route, which is
    # correct across junctions (the site frame's along-coordinate is not, e.g. Town01 road 1 starts at a junction)
    def _init_route(self):
        lp = self.agent.get_local_planner()
        plan = list(lp.get_plan() if hasattr(lp, 'get_plan') else lp._waypoints_queue)   # 0.9.12: no get_plan()
        self.route = [wp.transform.location for wp, _ in plan] or [self.actor.get_location()]
        self.cum = [0.0]
        for p0, p1 in zip(self.route, self.route[1:]):
            self.cum.append(self.cum[-1] + p0.distance(p1))
        self.ri = 0

    def route_s(self, loc=None):
        """Distance along the planned route to the route point nearest `loc` (default: the ego, whose progress
        index only moves forward)."""
        if loc is None:
            here = self.actor.get_location()
            k = min(range(self.ri, min(len(self.route), self.ri + 60)), key=lambda j: su.dist2d(self.route[j], here))
            self.ri = k
            return self.cum[k]
        return self.cum[min(range(len(self.route)), key=lambda j: su.dist2d(self.route[j], loc))]

    def plan_key(self, key_t, key_a, view_gap):
        """Aim: be `view_gap` m (route) before the key moment's spot when it happens, key_t s after the trigger.
        The trigger fires when the ego, at the reduced speed, is key_t s from that point."""
        self.key_t = key_t
        self.key_s = self.route_s(self.ctx.site.lane_point(key_a).transform.location)
        self.target_s = self.key_s - view_gap
        self.trigger_s = self.target_s - self.v_slow * key_t

    @property
    def v_slow(self):
        return self.slow_factor * self.kmh / 3.6

    def target_mps(self, t, hold):
        """Before the trigger: cruise. Trigger -> key moment: the speed (between 2/3 and full cruise) that reaches
        the target point in time, which makes up for traffic-light / traffic delays. From the key moment until
        PASS m past its spot: 2/3 of the cruise speed. Then cruise."""
        cruise = self.kmh / 3.6
        s_now = self.route_s()
        if t is None:
            self.state = 'approach'
            return cruise
        if s_now >= getattr(self, 'slow_until_s', self.key_s + self.PASS):
            self.state = 'leave'
            return cruise
        t_s = t * self.ctx.args.sim_dt
        if t_s < self.key_t:
            self.state = 'pace'
            return max(self.v_slow, min(cruise, (self.target_s - s_now) / max(self.key_t - t_s, 0.5)))
        self.state = 'slow'
        return self.v_slow

    def step(self, t, hold, hazards):
        v = self.target_mps(t, hold)
        cap = getattr(self, 'cap_s', None)    # 2026-10-21: a scene can hold the ego short of a route point (cyclist bag)
        if cap is not None:
            v = min(v, max(0.0, (cap - self.route_s()) / 1.5))
        if v <= 0.0 or self.blocked(hazards):
            self.actor.apply_control(carla.VehicleControl(brake=1.0))
            return
        self.agent.set_target_speed(v * 3.6)
        self.actor.apply_control(self.agent.run_step())

    def meta(self):
        return {'ego_model': self.model, 'ego_color': self.color, 'ego_cruise_kmh': round(self.kmh, 1),
                'ego_view_end_back_m': self.stop_back, 'ego_view_angle_deg': round(self.view_angle, 1),
                'ego_slow_factor': round(self.slow_factor, 3),
                'ego_route_key_s': round(getattr(self, 'key_s', 0.0), 1),
                'ego_route_trigger_s': round(getattr(self, 'trigger_s', 0.0), 1),
                'ego_slow_kmh': round(self.slow_factor * self.kmh, 1)}


# ── walkers ──────────────────────────────────────────────────────────────────

# Fixed (not random) nudges in the site frame (along, toward-road) tried when a spawn spot is blocked by
# sidewalk furniture (hedges/planters/benches on Town10HD) or another walker; fixed so both variants match.
_NUDGES = [(0, 0), (0.6, 0), (-0.6, 0), (0, 0.5), (0, -0.5), (1.2, 0), (-1.2, 0), (0.6, 0.5), (-0.6, 0.5),
           (0.6, -0.5), (-0.6, -0.5), (1.8, 0), (-1.8, 0), (0, 1.0), (0, -1.0), (2.4, 0), (-2.4, 0)]


def spawn_walker(ctx, bp, loc, yaw=0.0):
    ax, tr = ctx.site.axis_at(loc), ctx.site.to_road_at(loc)
    for da, dd in _NUDGES:
        p = carla.Location(loc.x + ax.x * da + tr.x * dd, loc.y + ax.y * da + tr.y * dd, loc.z + 1.0)
        w = ctx.world.try_spawn_actor(bp, carla.Transform(p, carla.Rotation(yaw=yaw)))
        if w is not None:
            ctx.sess.register(w)
            return w
    raise RuntimeError(f'walker {bp.id} could not be spawned near {loc}')


def pick_walkers(ctx, age, n, exclude=()):
    pool = [b for b in su.walker_bps(ctx.world, age) if b.id not in exclude and b.id not in POLICE_IDS]
    return ctx.rng.sample(pool, n)


# ── sidewalk guard (2026-10-20): scripted pedestrians must not step into the road ──
# Set by run(): the map, and whether the scene allows street crossings (Scene.ALLOW_STREET, e.g. the collision
# scene). walk() steers a walker that is on the sidewalk away from any road lane ahead (it follows the sidewalk
# round bends and corners) and stops it if every direction leads into the road.
_GUARD = {'map': None}
_ROAD = carla.LaneType.Driving | carla.LaneType.Parking | carla.LaneType.Biking | carla.LaneType.Bidirectional


def in_road(loc, margin=0.0):
    """True when loc (any height) lies inside a road lane. Height-independent: the nearest road-lane waypoint is
    found by projection and the point must be within half that lane's width of its centre line (a direct
    project_to_road=False lookup is height-sensitive and missed walkers whose origin is ~1 m up). Shoulder
    strips at the kerb do not count: walkers often clip them, and treating them as road trapped the guard.
    margin > 0 also counts points that close to a road lane (the guard keeps a body width off the kerb line)."""
    m = _GUARD['map']
    if m is None:
        return False
    wp = m.get_waypoint(carla.Location(loc.x, loc.y, loc.z), project_to_road=True, lane_type=_ROAD)
    if wp is None:
        return False
    c = wp.transform.location
    return math.hypot(loc.x - c.x, loc.y - c.y) < wp.lane_width / 2.0 - 0.05 + margin


def _sidewalk_dir(w, d, spd):
    """Heading that keeps a walker out of the road and clear of obstacles: the commanded one if the next stretch
    is clear, else the smallest rotation (up to +-100 deg) that is - so the walker follows the sidewalk round bends
    and corners and walks round benches, bins, poles and trees. The look-ahead grows with speed (a runner needs
    ~1 m to stop). If no heading clears both, obstacles are ignored (old road-only rule). A walker that is
    already in the road and has no clear heading walks back to the nearest sidewalk. None = stop (every heading
    leads into the road)."""
    loc = w.get_location()
    guard = _GUARD['map'] is not None
    look, probe = 0.6 + 0.35 * spd, 0.5 + 0.3 * spd
    cands = []
    for ang in (0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100):
        a = math.radians(ang)
        c, s_ = math.cos(a), math.sin(a)
        r = carla.Vector3D(d.x * c - d.y * s_, d.x * s_ + d.y * c, 0.0)
        if guard and in_road(carla.Location(loc.x + r.x * look, loc.y + r.y * look, loc.z), margin=0.25):
            continue
        if not obstacle_ahead(w, r, probe, loc):
            return r
        cands.append(r)
    if cands:
        return cands[0]
    if not guard or not in_road(loc):
        return None if guard else d
    sw = _GUARD['map'].get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
    return su.unit2d(loc, sw.transform.location) if sw is not None else d


# ── obstacle avoidance (2026-10-20): walkers got stuck on benches, bins, poles, trees and on each other (CARLA's
# walker physics has no avoidance, and KerbHelper then "stepped" them up onto the object). walk() probes each
# heading with a knee-high ray (props the scenes spawn have collisions off, so carried / dropped props are not
# hit) and turns round obstacles; a walker that still makes no progress against an obstacle or another walker
# side-steps for a moment. run() sets _GUARD['world'/'tick'/'ticks'].
_L = carla.CityObjectLabel
_OBSTACLE = {_L.Buildings, _L.Fences, _L.Other, _L.Poles, _L.TrafficSigns, _L.Vegetation, _L.Walls, _L.Bridge,
             _L.GuardRail, _L.TrafficLight, _L.Static, _L.Dynamic, _L.RailTrack}
_HALF_H = {}      # walker id -> bounding-box half height (location is the capsule centre)
_STUCK = {}       # walker id -> progress / detour state


def obstacle_ahead(w, direction, dist, loc=None):
    """True if a knee-high ray (0.4 m above the walker's feet) from the walker hits a static obstacle within
    dist m along direction."""
    world = _GUARD.get('world')
    if world is None:
        return False
    loc = loc or w.get_location()
    if w.id not in _HALF_H:
        _HALF_H[w.id] = w.bounding_box.extent.z
    z = loc.z - _HALF_H[w.id] + 0.4
    a = carla.Location(loc.x + direction.x * 0.2, loc.y + direction.y * 0.2, z)
    b = carla.Location(loc.x + direction.x * (0.3 + dist), loc.y + direction.y * (0.3 + dist), z)
    return any(p.label in _OBSTACLE for p in world.cast_ray(a, b))


def walker_ahead(w, direction, dist=1.0, half_width=0.65):
    """True if another walker stands within dist m in front of w (a corridor half_width m wide)."""
    world, tick = _GUARD.get('world'), _GUARD.get('tick')
    if world is None:
        return False
    if _GUARD.get('w_tick') != tick:                       # all walkers' positions, once per tick
        _GUARD['w_tick'] = tick
        _GUARD['walkers'] = [(a.id, a.get_location()) for a in world.get_actors().filter('walker.pedestrian.*')]
    loc = w.get_location()
    for wid, p in _GUARD['walkers']:
        if wid == w.id:
            continue
        dx, dy = p.x - loc.x, p.y - loc.y
        ahead, lat = dx * direction.x + dy * direction.y, -dx * direction.y + dy * direction.x
        if 0.0 < ahead < dist and abs(lat) < half_width:
            return True
    return False


def _unstick(w, d, spd):
    """Side-step a walker that has not moved 0.25 m for 0.5 s while an obstacle or another walker is right in front
    of it (a kerb with nothing in front is left to KerbHelper), or for 1.2 s whatever blocks it (something the
    probes miss: a runner just beside the corridor, an object below knee height). Returns the heading to use."""
    tick = _GUARD.get('tick')
    if tick is None:
        return d
    loc = w.get_location()
    st = _STUCK.get(w.id)
    if st is None:
        st = _STUCK[w.id] = {'p': loc, 'i': tick, 'until': -1, 'n': 0, 'dir': d}
    if tick < st['until']:
        return st['dir']
    if su.dist2d(loc, st['p']) > 0.25:
        st['p'], st['i'] = loc, tick
        return d
    if tick - st['i'] < _GUARD['ticks'](0.5) or (tick - st['i'] < _GUARD['ticks'](1.2) and
                                                 not (obstacle_ahead(w, d, 0.5, loc) or walker_ahead(w, d))):
        return d
    st['n'] += 1
    for sgn in ((1, -1) if st['n'] % 2 else (-1, 1)):      # alternate sides; take one that is clear
        a = math.radians(75 * sgn)
        r = carla.Vector3D(d.x * math.cos(a) - d.y * math.sin(a), d.x * math.sin(a) + d.y * math.cos(a), 0.0)
        if not obstacle_ahead(w, r, 0.6, loc) and not walker_ahead(w, r, 0.8) and \
                not (_GUARD['map'] is not None and in_road(carla.Location(loc.x + r.x, loc.y + r.y, loc.z), 0.25)):
            break
    st.update(dir=r, until=tick + _GUARD['ticks'](0.6), p=loc, i=tick)
    _GUARD['unstuck'] = _GUARD.get('unstuck', 0) + 1
    return r


def is_detouring(w):
    st = _STUCK.get(w.id)
    return st is not None and _GUARD.get('tick') is not None and _GUARD['tick'] < st['until']


def road_ahead(w, direction, dist=2.5):
    """True if walking `dist` m straight on would reach the road (block end / intersection corner): scenes stop a
    runner there, before the kerb, instead of letting the guard halt it on the kerb line where others push it in."""
    if _GUARD['map'] is None:
        return False
    loc = w.get_location()
    k = 0.5
    while k <= dist + 1e-6:
        if in_road(carla.Location(loc.x + direction.x * k, loc.y + direction.y * k, loc.z), margin=0.25):
            return True
        k += 0.5
    return False


def sidewalk_heading(loc, ref):
    """Unit heading along the sidewalk nearest loc, pointing the way of ref (a walker that has turned a corner
    follows the cross street's sidewalk). ref itself while the nearest sidewalk still runs across it (at the corner)."""
    m = _GUARD['map']
    wp = m.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk) if m is not None else None
    if wp is None:
        return ref
    f = wp.transform.get_forward_vector()
    n = math.hypot(f.x, f.y) or 1.0
    dot = (f.x * ref.x + f.y * ref.y) / n
    if abs(dot) < 0.6:
        return ref
    sg = 1.0 if dot > 0 else -1.0
    return carla.Vector3D(sg * f.x / n, sg * f.y / n, 0.0)


def walk(w, direction, spd):
    if spd > 0 and (_GUARD['map'] is not None or _GUARD.get('world') is not None):
        direction = _sidewalk_dir(w, _unstick(w, direction, spd), spd)
        if direction is None:
            direction, spd = carla.Vector3D(0.0, 0.0, 0.0), 0.0
    w.apply_control(carla.WalkerControl(direction=direction, speed=spd))


def stand(w, face=None):
    _STUCK.pop(w.id, None)
    d = face if face is not None else carla.Vector3D(0.0, 0.0, 0.0)
    w.apply_control(carla.WalkerControl(direction=d, speed=0.0))


_WALK_TO = {}     # walker id -> (target, best distance, tick of the last improvement)


def walk_to(w, target, spd, tol=0.5):
    """Walk toward target; returns True (and stops) when within tol. Slows down on the last metre (walkers used to
    overshoot and circle the spot), and counts as arrived when no closer for 1.5 s within 1.5 m, or for 3 s
    further out (the spot is blocked by an obstacle, a person, or - held back by the sidewalk guard - the road)."""
    loc = w.get_location()
    dist = su.dist2d(loc, target)
    tick = _GUARD.get('tick')
    if tick is not None:
        prev = _WALK_TO.get(w.id)
        if prev is None or su.dist2d(prev[0], target) > 0.3 or dist < prev[1] - 0.1:
            _WALK_TO[w.id] = prev = (target, dist, tick)
        elif tick - prev[2] > _GUARD['ticks'](1.5 if dist < 1.5 else 3.0):
            dist = 0.0
    if dist < tol:
        stand(w)
        return True
    walk(w, su.unit2d(loc, target), min(spd, max(0.4, 1.5 * dist)))
    return False


def sway(d, rng, amount):
    w = rng.uniform(-amount, amount)
    n = math.hypot(d.x - d.y * w, d.y + d.x * w) or 1.0
    return carla.Vector3D((d.x - d.y * w) / n, (d.y + d.x * w) / n, 0.0)


class Idler:
    """Keep a walker busy before its scene starts (phase 2: everyone used to stand frozen until the trigger):
    short strolls back and forth along its sidewalk line around an anchor, with brief pauses ("looking
    around") at each end. It stays within +-span of the anchor, so the scene's planned positions (key()) hold.
    Uses the site frame (works on both sides / mirrored / shifted views) and its own RNG stream.
    followers = [(walker, da, d)]: companions that stroll with it in formation, da m along and on line d (a parent
    and child side by side, a thief tailing the victim)."""

    def __init__(self, ctx, w, anchor_a, d, seed, span=(1.5, 3.5), v=(0.5, 1.0), pause=(0.3, 1.2), followers=()):
        self.ctx, self.w, self.anchor, self.d = ctx, w, anchor_a, d
        self.r = random.Random(seed)
        self.span, self.vr, self.pr = span, v, pause
        self.followers = list(followers)
        self.sign = self.r.choice([-1, 1])
        self._new_leg()

    def _new_leg(self):
        self.target = self.anchor + self.sign * self.r.uniform(*self.span)
        self.v = self.r.uniform(*self.vr)
        self.wait = 0

    def update(self, kerb=None, i=0):
        self._lead(kerb, i)
        site, la = self.ctx.site, self.ctx.site.along(self.w.get_location())
        for f, da, d in self.followers:          # keep formation: catch up / ease off along the leader's line
            fl = f.get_location()
            err = (la + da) - site.along(fl)
            if self.wait > 0 and abs(err) < 0.4:
                stand(f, face=site.follow(fl, self.sign, d))
                continue
            sg = self.sign if abs(err) < 0.4 else (1 if err > 0 else -1)
            v = self.v + 0.8 * err * sg if sg == self.sign else min(1.4, 0.6 * abs(err) + 0.3)
            dirn = site.follow(fl, sg, d)
            walk(f, dirn, max(0.3, min(1.5, v)))
            if kerb is not None:
                kerb.update(f, dirn, i)

    def _lead(self, kerb, i):
        site, loc = self.ctx.site, self.w.get_location()
        if self.wait > 0:                       # pause at the turn: stand, facing the next leg
            self.wait -= 1
            stand(self.w, face=site.follow(loc, self.sign, self.d))
            return
        a = site.along(loc)
        if (a - self.target) * self.sign >= 0:  # reached the end of this leg: pause, then turn around
            self.sign = -self.sign
            self._new_leg()
            self.wait = self.ctx.ticks(self.r.uniform(*self.pr))
            stand(self.w, face=site.follow(loc, self.sign, self.d))
            return
        dirn = site.follow(loc, self.sign, self.d)
        walk(self.w, dirn, self.v)
        if kerb is not None:
            kerb.update(self.w, dirn, i)


class Fidget:
    """A walker in a standing group (people chatting) that does not freeze: every few seconds it shifts a small step
    round the group's centre and turns back to face it. fps: frames per second (no Ctx needed)."""

    def __init__(self, w, centre, seed, fps, every=(1.5, 4.0), step=(0.2, 0.5)):
        self.w, self.c, self.fps = w, centre, fps
        self.r = random.Random(seed)
        self.every, self.step = every, step
        self.wait, self.goal = int(self.r.uniform(0.0, every[1]) * fps), None

    def update(self):
        loc = self.w.get_location()
        face = su.unit2d(loc, self.c)
        if self.goal is not None:
            if walk_to(self.w, self.goal, 0.6, tol=0.12) or self.k <= 0:
                self.goal = None
                stand(self.w, face=face)
            self.k -= 1
            return
        stand(self.w, face=face)
        self.wait -= 1
        if self.wait <= 0:                      # a small step sideways / back, round the centre
            ang = math.atan2(loc.y - self.c.y, loc.x - self.c.x) + self.r.uniform(-0.35, 0.35)
            rad = max(0.5, su.dist2d(loc, self.c) + self.r.uniform(-0.15, 0.15))
            self.goal = carla.Location(self.c.x + rad * math.cos(ang), self.c.y + rad * math.sin(ang), loc.z)
            if su.dist2d(self.goal, loc) < self.step[0]:
                self.goal = None
            self.k = int(1.5 * self.fps)
            self.wait = int(self.r.uniform(*self.every) * self.fps)


class KerbHelper:
    """Lifted from child_chase_game: a walker pushing against a high kerb (Town03/05/10HD) gets a small
    step-up (0.3 m up, 0.35 m forward) after 0.75 s without progress."""

    def __init__(self, ctx):
        self.ctx, self.last, self.count = ctx, {}, 0

    def update(self, w, direction, i):
        loc = w.get_location()
        p, t0 = self.last.get(w.id, (loc, i))
        prog = (loc.x - p.x) * direction.x + (loc.y - p.y) * direction.y   # progress along the commanded heading
        if prog > 0.2:
            self.last[w.id] = (loc, i)
        elif i - t0 > self.ctx.ticks(0.75):
            if is_detouring(w) or obstacle_ahead(w, direction, 0.6, loc) or walker_ahead(w, direction, 0.9):
                self.last[w.id] = (loc, i)       # blocked by an object / a person, not a kerb: never climb onto it
                return
            step = carla.Location(loc.x + direction.x * 0.35, loc.y + direction.y * 0.35, loc.z + 0.3)
            if _GUARD['map'] is not None and in_road(step) and not in_road(loc):
                self.last[w.id] = (loc, i)       # held at the kerb by the sidewalk guard: never lift into the road
                return
            w.set_location(step)
            self.last[w.id] = (w.get_location(), i)
            self.count += 1

    def reset(self, w):
        self.last.pop(w.id, None)


# ── props ────────────────────────────────────────────────────────────────────

def spawn_prop(ctx, bp_id, loc, yaw=0.0):
    p = ctx.world.try_spawn_actor(ctx.world.get_blueprint_library().find(bp_id),
                                  carla.Transform(loc, carla.Rotation(yaw=yaw)))
    if p is None:
        raise RuntimeError(f'prop {bp_id} could not be spawned at {loc}')
    ctx.sess.register(p)
    p.set_simulate_physics(False)
    try:
        p.set_collisions(False)      # a carried/racked prop must not collide with its carrier (bike got launched)
    except (AttributeError, RuntimeError):
        pass
    return p


def _rot(rot, x, y, z):
    """Rotate a local vector (x fwd, y right, z up) by `rot` (no translation)."""
    return carla.Transform(carla.Location(), rot).transform(carla.Location(x=x, y=y, z=z))


def _place(prop, centre, rot):
    """Pose `prop` so its bounding-box centre is at world `centre` (the pivot of most CARLA props is not the
    centre: bags hang from a pivot at the handle, boxes stand on a pivot at the base)."""
    c = _rot(rot, prop.bounding_box.location.x, prop.bounding_box.location.y, prop.bounding_box.location.z)
    prop.set_transform(carla.Transform(carla.Location(centre.x - c.x, centre.y - c.y, centre.z - c.z), rot))


def half_height(prop, rot):
    """Vertical half-size of the prop's bounding box when posed with `rot` (to rest it on the ground)."""
    e = prop.bounding_box.extent
    return max(_rot(rot, sx * e.x, sy * e.y, sz * e.z).z for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))


GRIPS = {'static.prop.travelcase': 'roll'}     # trolley suitcase: pulled on its wheels, not lifted


class PropOnHand:
    """Keep a prop in a walker's hand every tick.

    CARLA 0.9.16 `get_bones()` returns the static reference pose (the hand bone stays at hip height out to the
    side while the walk animation plays, measured in docs/LESSONS.md), so the hand is modelled in the walker's frame:
    height from the walker's capsule (children get a lower hand), the prop's real size from its bounding box,
    and the walker's next-tick position (velocity * dt) so a running carrier does not leave the prop behind.
      grip 'hang'  : bag hangs from the hand beside the thigh (top of the bag at the hand), small pendulum swing
      grip 'front' : box held with both hands in front of the chest; `lift` stacks boxes on top of each other
      grip 'roll'  : trolley case pulled behind on its wheels, handle in the hand
    """
    STRIDE = 1.5            # m per arm-swing cycle

    def __init__(self, prop, walker, bone='crl_hand__R', grip=None, lift=0.0, yaw=0.0, dt=0.039):
        self.prop, self.walker = prop, walker
        self.side = -1.0 if bone.endswith('L') else 1.0
        self.grip = grip or GRIPS.get(prop.type_id, 'hang')
        self.e = prop.bounding_box.extent
        self.lift, self.yaw, self.dt = lift, yaw, dt
        self.phase, self.last = 0.0, None

    def update(self):
        tf, v = self.walker.get_transform(), self.walker.get_velocity()
        loc = carla.Location(tf.location.x + v.x * self.dt, tf.location.y + v.y * self.dt, tf.location.z)
        if self.last is not None:
            self.phase += 2 * math.pi * su.dist2d(loc, self.last) / self.STRIDE
        self.last = loc
        half = self.walker.bounding_box.extent.z
        ground, height = loc.z - half, 2.0 * half
        yaw = tf.rotation.yaw
        f = carla.Vector3D(math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0)
        r = carla.Vector3D(-f.y, f.x, 0.0)
        sw = math.sin(self.phase)
        e = self.e

        def at(x, y, z):
            return carla.Location(loc.x + f.x * x + r.x * y, loc.y + f.y * x + r.y * y, z)

        hand_z = ground + 0.43 * height
        if self.grip == 'front':
            rot = carla.Rotation(yaw=yaw + self.yaw, roll=1.0 * sw)
            _place(self.prop, at(0.19 + e.x + 0.04, 0.015 * sw, ground + 0.42 * height + self.lift + e.z), rot)
        elif self.grip == 'roll':
            # spinner case rolled upright on its wheels beside/behind the hand, leaning slightly back
            rot = carla.Rotation(pitch=-8.0, yaw=yaw + 90.0 * self.side, roll=0.0)
            hz = half_height(self.prop, rot)
            _place(self.prop, at(-0.20, self.side * (0.22 + e.x * 0.5), ground + hz), rot)
        else:
            rot = carla.Rotation(pitch=-5.0 * sw, yaw=yaw + self.yaw, roll=2.0 * sw * self.side)
            _place(self.prop, at(0.02 + 0.05 * sw, self.side * (0.17 + e.y), hand_z - e.z), rot)


class PropOnVehicle:
    """Prop on a bike's rear rack, in the bike's frame (nominal_bag/bike_normal used world-axis offsets);
    z = height of the rack (the bottom of the prop) above the bike's origin."""

    def __init__(self, prop, vehicle, x=-0.45, y=0.0, z=0.80):
        self.prop, self.vehicle, self.x, self.y, self.z = prop, vehicle, x, y, z

    def update(self):
        tf = self.vehicle.get_transform()
        rot = carla.Rotation(yaw=tf.rotation.yaw)
        _place(self.prop, rel_to_world(tf, self.x, self.y, self.z + half_height(self.prop, rot)), rot)


class Lower:
    """Move a prop from where it is to `dest` over `ticks` (accelerating like a drop) and rest it on the ground
    at `ground_z`. tumble_deg rolls it on the way; the end pose is snapped to the nearest face (multiple of 90)
    so a box lands flat on a side instead of balancing on an edge. yaw_deg spins it about the vertical."""

    def __init__(self, prop, dest, ticks, tumble_deg=0.0, ground_z=None, yaw_deg=0.0):
        tf = prop.get_transform()
        self.prop, self.n, self.k = prop, max(1, ticks), 0
        self.rot0 = tf.rotation
        c = _rot(tf.rotation, prop.bounding_box.location.x, prop.bounding_box.location.y,
                 prop.bounding_box.location.z)
        self.a = carla.Location(tf.location.x + c.x, tf.location.y + c.y, tf.location.z + c.z)   # bbox centre
        roll_end = 90.0 * round((tf.rotation.roll + tumble_deg) / 90.0)
        self.rot1 = carla.Rotation(pitch=0.0, yaw=tf.rotation.yaw + yaw_deg, roll=roll_end)
        gz = ground_z if ground_z is not None else dest.z
        self.b = carla.Location(dest.x, dest.y, gz + half_height(prop, self.rot1))

    def update(self):
        if self.k >= self.n:
            return True
        self.k += 1
        p = self.k / self.n
        e = p * p                                       # accelerate like a drop
        loc = carla.Location(self.a.x + (self.b.x - self.a.x) * p, self.a.y + (self.b.y - self.a.y) * p,
                             self.a.z + (self.b.z - self.a.z) * e)
        r0, r1 = self.rot0, self.rot1
        rot = carla.Rotation(pitch=r0.pitch + (r1.pitch - r0.pitch) * p, yaw=r0.yaw + (r1.yaw - r0.yaw) * p,
                             roll=r0.roll + (r1.roll - r0.roll) * p)
        _place(self.prop, loc, rot)
        return self.k >= self.n


def ground_z_at(ctx, loc, default):
    """Height of the surface under loc (sidewalk or road)."""
    try:
        # start just above the pavement: from 2 m up the ray hit walkers standing on the spot (bag at head height)
        gp = ctx.world.ground_projection(carla.Location(loc.x, loc.y, loc.z + 0.6), 3.0)
        if gp is not None:
            return gp.location.z
    except Exception:
        pass
    return default


# ── people carried / falling ─────────────────────────────────────────────────

# walkers moved by set_transform (Carry, Fall): their reported speed is meaningless, so kit.run's launch guard leaves
# them alone (2026-10-21: it reset a falling pedestrian every tick and left them lying 1.3 m up, on the car's hood)
_SCRIPTED = set()


class Carry:
    """child-abduction-scene: carried walker has physics off and is teleported in front of the carrier."""

    def __init__(self, carried, carrier, dist=0.55, lift=0.35):
        self.carried, self.carrier, self.dist, self.lift = carried, carrier, dist, lift
        carried.apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))
        carried.set_simulate_physics(False)
        _SCRIPTED.add(carried.id)

    def update(self):
        tf = self.carrier.get_transform()
        # in front of the carrier; if that is over the road (the carrier stopped by the sidewalk guard at a corner),
        # hold the carried person at the side, the other side or behind instead (2026-10-20)
        for x, y, yaw in ((self.dist, 0.0, 0.0), (0.0, self.dist, 90.0), (0.0, -self.dist, -90.0),
                          (-self.dist, 0.0, 180.0)):
            loc = rel_to_world(tf, x, y, self.lift)
            if not in_road(loc, margin=0.2):
                break
        rot = carla.Rotation(pitch=tf.rotation.pitch, yaw=tf.rotation.yaw + yaw, roll=tf.rotation.roll)
        self.carried.set_transform(carla.Transform(loc, rot))


class Fall:
    """Scripted fall (0.9.16 has no walker ragdoll and no WalkerBoneControl): physics off, the whole walker
    rotates to lying (pitch -> +/-90) toward `direction` while its origin drops to `lie_z` above the ground."""

    def __init__(self, ctx, walker, direction, ticks=None, backward=False, lie_z=0.25, slide=0.5, arc=0.0,
                 slide_ticks=None):
        self.w, self.ctx = walker, ctx
        self.n = ticks or ctx.ticks(0.7)
        tf = walker.get_transform()
        self.loc0 = tf.location
        self.yaw = yaw_of(direction)
        self.sign = 1.0 if backward else -1.0
        # standing walker: origin = capsule centre, so the ground is one half-height below it
        # (a ray probe from above hit the walker's own capsule and left the body floating ~1.5 m up)
        self.ground = tf.location.z - walker.bounding_box.extent.z
        self.lie_z, self.slide, self.d, self.k, self.arc = lie_z, slide, direction, 0, arc   # arc: thrown up (m)
        # slide_ticks: the slide runs longer than the fall, at a constant deceleration to rest (thrown by a car)
        self.ns = slide_ticks
        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))
        walker.set_simulate_physics(False)
        _SCRIPTED.add(walker.id)

    def update(self):
        if self.k > max(self.n, self.ns or 0):
            return True
        p = min(1.0, self.k / self.n)
        e = math.sin(p * math.pi / 2)
        q = 1.0 - (1.0 - min(1.0, self.k / self.ns)) ** 2 if self.ns else e
        z = self.loc0.z + (self.ground + self.lie_z - self.loc0.z) * (p * p) + self.arc * math.sin(p * math.pi)
        loc = carla.Location(self.loc0.x + self.d.x * self.slide * q, self.loc0.y + self.d.y * self.slide * q, z)
        self.w.set_transform(carla.Transform(loc, carla.Rotation(pitch=self.sign * 88.0 * e, yaw=self.yaw)))
        self.k += 1
        return False


# ── crowds (ped-scenario/scenario6-2) ────────────────────────────────────────

def ring(centre, n, radius, phase=0.0):
    """n points on a circle; each faces the centre (talking group / star)."""
    pts = []
    for k in range(n):
        ang = phase + 2 * math.pi * k / n
        p = carla.Location(centre.x + radius * math.cos(ang), centre.y + radius * math.sin(ang), centre.z)
        pts.append((p, math.degrees(ang) + 180.0))
    return pts


# ── bikes ────────────────────────────────────────────────────────────────────

BIKES = ['vehicle.bh.crossbike', 'vehicle.gazelle.omafiets', 'vehicle.diamondback.century']


class Rider:
    """Bike that follows the site lane at a lateral offset from the kerb (offset_fn(t) metres into the
    street), with a P speed controller (nominal_bag/bike_normal get_throttle) and pure-pursuit steering."""

    def __init__(self, ctx, actor, kmh, max_thr=0.7):
        self.ctx, self.v, self.kmh, self.max_thr = ctx, actor, kmh, max_thr   # max_thr: throttle when > 2 km/h slow

    def drive(self, offset_m, kmh=None, brake=False, weave_steer=0.0, direction=1.0):
        """Follow the line `offset_m` from the kerb (+ = into the street); direction +1 = ego's heading."""
        site = self.ctx.site
        tf = self.v.get_transform()
        a = site.along(tf.location) + 4.0 * direction
        tgt = site.at(a, offset_m)
        f = tf.get_forward_vector()
        dx, dy = tgt.x - tf.location.x, tgt.y - tf.location.y
        ang = math.degrees(math.atan2(f.x * dy - f.y * dx, f.x * dx + f.y * dy))
        steer = max(-1.0, min(1.0, ang / 40.0 + weave_steer))
        if brake:
            self.v.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=steer))
            return
        target = kmh if kmh is not None else self.kmh
        spd = 3.6 * su.speed(self.v)
        thr = 0.0 if spd >= target else (self.max_thr if spd < target - 2.0 else 0.3)
        self.v.apply_control(carla.VehicleControl(throttle=thr, steer=steer))


# ── scene base + runner ──────────────────────────────────────────────────────

class Scene:
    NAME = ''
    CATEGORY = ''
    WEATHERS = ['ClearNoon', 'CloudySunset', 'WetNoon', 'SoftRainNoon', 'ClearSunset']
    TRIGGER_DIST = 30.0     # (phase 1; unused) the trigger now comes from Scene.key(), see run()
    AFTER = 30.0            # clip length after the trigger (simulated s)
    HOLD = 22.0             # ego releases this long after the trigger
    STOP_BACK = 10.0        # ego stops this far before the site centre
    S_MID = (26.0, 34.0)    # site centre along the road (m from the road start)
    KEEP_OUT = 12.0         # no background walkers spawned within this radius of the site
    # (side, mirrored) layouts this scene supports; seeds 0-3 cycle through them, seed 4+ draws one at random.
    # mirrored = the along-axis is reversed: people move away from the ego instead of toward it.
    LAYOUTS = [('right', False), ('left', True), ('right', True), ('left', False)]
    VIEW_GAP = 25.0         # ego distance before the key moment's spot when it happens (phase 2 timing; 12 m was
                            # too late - the ego passed within ~2 s, user 2026-10-16)
    ONCOMING = 4            # TM cars in the oncoming lane of the site road (pass through the dashcam view)
    CLEAR_OPP_LANE = False  # True: no background car may spawn in the site road's oncoming lane (scripted traffic)
    ALLOW_STREET = False    # True: scripted pedestrians may enter the road (the sidewalk guard is off)
    DESCRIPTION = {'anomaly': '', 'nominal': ''}

    def __init__(self, ctx):
        self.ctx, self.rng, self.site = ctx, ctx.rng, ctx.site
        self.anomaly = ctx.args.variant == 'anomaly'
        self.ev_start = None
        self.ev_end = None
        self.tracked = []        # [(role, actor)] written to tracks every frame
        self.kerb = KerbHelper(ctx)

    @staticmethod
    def add_args(ap):
        pass

    def randomize(self):
        """Draw every random number here (before any actor exists) so both variants match."""

    def setup(self):
        raise NotImplementedError

    def hazards(self):
        return [a for _, a in self.tracked]

    def update(self, i, t):
        """t = ticks since trigger (None before). Return a short status string."""
        raise NotImplementedError

    def go(self, w, sign, d, spd):
        """Walk along the (possibly curved) sidewalk: sign -1 = toward the ego, +1 = away; d = kerb offset."""
        dirn = self.site.follow(w.get_location(), sign, d)
        walk(w, dirn, spd)
        return dirn

    def mark_start(self, i):
        if self.anomaly and self.ev_start is None:
            self.ev_start = i

    def mark_end(self, i):
        if self.anomaly and self.ev_start is not None and self.ev_end is None:
            self.ev_end = i

    def meta(self):
        return {}

    def key(self):
        """(seconds after the trigger, along-position) of the anomaly's key moment, from the drawn timings.
        The runner starts the scene clock so the ego (at its reduced speed) is ~VIEW_GAP m before that spot then."""
        return 6.0, 0.0

    def cctv_focus(self):
        """(a_lo, a_hi, d_lo, d_hi) in this scene's view frame: the area where the anomaly plays out. The CCTV camera
        is aimed at it and set back until all of it is in the picture (2026-10-21: the fixed camera missed far-side
        and travelling events). Default: 8 m either side of the key moment, on the sidewalk; scenes whose anomaly
        travels or happens in the road override it."""
        _, a = self.key()
        return a - 8.0, a + 8.0, -2.0, 0.3

    CCTV_FROM = 'lo'        # CCTV stands behind the focus area's 'lo' end (the ego's approach side) looking ahead, or
                            # beyond its 'hi' end looking back: for anomalies running toward the ego, so the runner
                            # moves away from the camera and stays in the picture instead of passing under it

    def cctv_points(self):
        """The focus area's corners as world locations (multi_scene unions its components')."""
        a_lo, a_hi, d_lo, d_hi = self.cctv_focus()
        return [self.site.at(a, d) for a in (a_lo, a_hi) for d in (d_lo, d_hi)]


def cctv_transform_auto(view, points, args, from_end='lo'):
    """Pole camera framing `points` (world locations): on the opposite side of the road from the area, args.cctv_back
    m behind its near end (the ego's approach side; from_end='hi': beyond its far end, looking back toward the ego),
    args.cctv_height m up, aimed at the area's centre; moved back
    in 2 m steps (up to 40 m) until every point is inside 85 % of the horizontal field of view. Then the user
    offsets --cctv-yaw / --cctv-pitch. Returns (transform, info for labels.json)."""
    ad = [(view.along(p), view.kerb_dist(p)) for p in points]
    a_lo, a_hi = min(a for a, _ in ad), max(a for a, _ in ad)
    d_lo, d_hi = min(d for _, d in ad), max(d for _, d in ad)
    d_mid = 0.5 * (d_lo + d_hi)
    d_cam = view.road_width + 2.0 if d_mid < view.road_width / 2.0 else -2.0      # across the road from the area
    target = view.at(0.5 * (a_lo + a_hi), d_mid)
    target.z = view.ground_z
    half = math.radians(args.cctv_fov or args.fov) / 2.0 * 0.85
    back = args.cctv_back
    while True:
        cam = view.at(a_lo - back if from_end == 'lo' else a_hi + back, d_cam)
        cam.z = view.ground_z + args.cctv_height
        yaw0 = math.atan2(target.y - cam.y, target.x - cam.x)
        worst = max(abs((math.atan2(p.y - cam.y, p.x - cam.x) - yaw0 + math.pi) % (2 * math.pi) - math.pi)
                    for p in points)
        if worst <= half or back >= 40.0:
            break
        back += 2.0
    rot = su.look_at(cam, target)
    rot = carla.Rotation(pitch=rot.pitch + args.cctv_pitch, yaw=rot.yaw + args.cctv_yaw, roll=0.0)
    info = {'cctv_mode': 'auto', 'cctv_focus_a': [round(a_lo, 1), round(a_hi, 1)],
            'cctv_focus_d': [round(d_lo, 1), round(d_hi, 1)], 'cctv_back_m': back,
            'cctv_side': 'far' if d_cam > 0 else 'near', 'cctv_from': from_end, 'cctv_fits': worst <= half}
    return carla.Transform(cam, rot), info


def pick_layout(SceneCls, args):
    """(side, mirrored) for this seed: cycles through Scene.LAYOUTS (offset per class so the classes don't all start
    with the same layout; maps with left_ok=False use the right-side layouts only); --side / --mirror override."""
    lay = SceneCls.LAYOUTS
    if not SIDEWALK_SITES[args.site].get('left_ok', True):        # this map: right side only (user: that's fine)
        lay = [l for l in lay if l[0] == 'right'] or lay
    off = sum(map(ord, getattr(SceneCls, 'SEED_NAME', SceneCls.NAME))) % len(lay)
    # seed % 5 picks the town (SITE_ORDER), so shift by seed // 5: seed 5 does not repeat seed 0's layout
    side, mirrored = lay[(args.seed + off + args.seed // 5) % len(lay)]
    if args.side != 'auto':
        side = args.side
    if args.mirror != 'auto':
        mirrored = args.mirror == '1'
    return side, mirrored


def spawn_oncoming(ctx, n):
    """Phase 2: n autopilot cars in the site road's oncoming lane, 25-110 m ahead of the site, so traffic
    passes the ego and the event in the dashcam (random map spawn points rarely reached the site)."""
    site, world, rng = ctx.real_site, ctx.world, ctx.rng
    if n <= 0 or site.opp_lane is None:
        return []
    bps = [world.get_blueprint_library().find(m) for m in car_pool(world)]
    out, a = [], rng.uniform(25.0, 35.0)
    while len(out) < n and a < 110.0:
        s_k = site.s_mid + a
        if not (0.5 <= s_k <= site.road_len - 0.5):
            break
        wp = ctx.cmap.get_waypoint_xodr(site.road, site.opp_lane, s_k)
        if wp is not None:
            bp = rng.choice(bps)
            if bp.has_attribute('color'):
                bp.set_attribute('color', '%d,%d,%d' % tuple(rng.randint(10, 245) for _ in range(3)))
            v = world.try_spawn_actor(bp, carla.Transform(wp.transform.location + carla.Location(z=0.4),
                                                          wp.transform.rotation))
            if v is not None:
                ctx.sess.register(v)
                v.set_autopilot(True, ctx.sess.tm.get_port())
                if hasattr(ctx.sess.tm, 'update_vehicle_lights'):   # CARLA >= 0.9.13
                    ctx.sess.tm.update_vehicle_lights(v, True)
                out.append(v)
        a += rng.uniform(14.0, 24.0)
    return out


def run(SceneCls):
    ap = su.base_argparser(SceneCls.NAME, duration=120)    # upper bound; clips end AFTER s past the trigger
    ap.add_argument('--site', default='auto', choices=['auto'] + list(SIDEWALK_SITES),
                    help='auto = SITE_ORDER[seed %% 5] (seeds 0-4 cover 5 towns)')
    ap.add_argument('--side', default='auto', choices=['auto', 'right', 'left'],
                    help='sidewalk the event happens on (auto = from the seed, see Scene.LAYOUTS)')
    ap.add_argument('--mirror', default='auto', choices=['auto', '0', '1'],
                    help='1 = people move away from the ego instead of toward it (auto = from the seed)')
    ap.add_argument('--bg-walkers', type=int, default=8)
    ap.add_argument('--actor-manifest', action='store_true', help='Record tracked actor blueprint types for semantic checks; observation only')
    ap.add_argument('--bg-vehicles', type=int, default=12, help='TM cars spawned near the site')
    ap.add_argument('--oncoming', type=int, default=-1,
                    help='TM cars placed in the oncoming lane of the site road (-1 = scene default)')
    SceneCls.add_args(ap)
    args = ap.parse_args()
    if args.site == 'auto':
        args.site = SITE_ORDER[args.seed % len(SITE_ORDER)]
    if args.weather == 'random':
        # seeds 0-4: the class's 5 weathers; seeds 5+: another preset per seed (same town as seed-5, so vary the rest)
        args.weather = (SceneCls.WEATHERS[args.seed % len(SceneCls.WEATHERS)] if args.seed < len(SceneCls.WEATHERS)
                        else random.Random(f'{getattr(SceneCls, "SEED_NAME", SceneCls.NAME)}:weather:{args.seed}').choice(
                            [w for w in su.WEATHER_PRESETS if w != SceneCls.WEATHERS[args.seed % len(SceneCls.WEATHERS)]]))
    site_cfg = SIDEWALK_SITES[args.site]
    args.town = site_cfg['town']
    rng = random.Random(f'{getattr(SceneCls, "SEED_NAME", SceneCls.NAME)}:{args.seed}')   # SEED_NAME: renamed scenes
    fps = 1.0 / args.sim_dt

    client, world = su.connect(args)
    cmap = world.get_map()
    weather, weather_p = su.pick_weather(world, rng, args.weather)
    # Event position: start from the seed's choice and slide along the road until the ego can stop with the
    # event inside its dashcam view (curved roads such as Town10HD road 5 have stretches where it can't).
    s0 = rng.uniform(*SceneCls.S_MID)
    road_len = max(w.s for w in cmap.generate_waypoints(1.0)
                   if w.road_id == site_cfg['road'] and w.lane_id == site_cfg['lane'])
    side, mirrored = pick_layout(SceneCls, args)
    site = None
    for side_try in ([side, 'right'] if side == 'left' else ['right']):
        for s_try in [s0 + 3.0 * k for k in range(0, 15)] + [s0 - 3.0 * k for k in range(1, 6)]:
            if not (12.0 <= s_try <= 0.75 * road_len):
                continue
            try:
                cand = SidewalkSite(cmap, site_cfg, s_try, road_len, side=side_try)
            except ValueError:
                continue
            # far-side events sit further off-axis (Town03 road 3: 24 m kerb to kerb, best 26 deg); the 90 deg
            # dashcam still sees them up to ~45 deg
            if find_stop(cand, SceneCls.STOP_BACK)[1] <= (25.0 if side_try == 'right' else 32.0):
                site = cand
                break
        if site is not None:
            break
    if site is None:
        raise RuntimeError(f'site {args.site}: no stretch where the event is inside the ego view')
    if site.side != side:
        print(f'[{SceneCls.NAME}] no usable {side} sidewalk on {args.site}: using the right one')
    view = MirroredSite(site) if mirrored else site
    ctx = Ctx(args=args, client=client, world=world, cmap=cmap, rng=rng, site=view, real_site=site, fps=fps,
              weather_p=weather_p, sess=None)
    scene = SceneCls(ctx)
    scene.randomize()
    out_dir = su.run_dir(args, SceneCls.NAME)
    print(f'[{SceneCls.NAME}] seed={args.seed} variant={args.variant} site={args.site} weather={weather} '
          f'side={site.side} mirrored={mirrored}')

    _GUARD['map'] = None if SceneCls.ALLOW_STREET else cmap
    _GUARD.update(world=world, ticks=ctx.ticks, tick=None, unstuck=0)
    _STUCK.clear()
    _WALK_TO.clear()
    _SCRIPTED.clear()
    with su.SyncSession(client, world, args) as sess:
        ctx.sess = sess
        scene.setup()
        actor_manifest = {role: actor.type_id for role, actor in scene.tracked} if args.actor_manifest else None
        ego = EgoCar(ctx, stop_back=SceneCls.STOP_BACK)
        start_loc = ego.actor.get_location()

        def in_ego_path(loc):     # spawn points on the ego's lane before the site would block its approach
            wp = cmap.get_waypoint(loc)
            return (su.dist2d(loc, start_loc) < 15.0 or
                    (wp.road_id == site.road and wp.lane_id == site.ego_lane and site.along(loc) < 10.0) or
                    (SceneCls.CLEAR_OPP_LANE and wp.road_id == site.road and wp.lane_id == site.opp_lane))
        su.spawn_background(sess, rng, n_walkers=args.bg_walkers, n_vehicles=args.bg_vehicles,
                            keep_out=(view.centre(), SceneCls.KEEP_OUT), near=view.centre(), avoid=in_ego_path)
        n_onc = getattr(scene, 'oncoming', SceneCls.ONCOMING) if args.oncoming < 0 else args.oncoming
        if site.side == 'left' and args.oncoming < 0:
            n_onc = 0          # placed oncoming cars queue in the lane right in front of a far-side event
        spawn_oncoming(ctx, n_onc)
        if args.cctv_mode == 'legacy':
            cctv_tf, cctv_info = view.cctv_transform(), {'cctv_mode': 'legacy'}
            cctv_tf.rotation.yaw += args.cctv_yaw
            cctv_tf.rotation.pitch += args.cctv_pitch
        else:
            cctv_tf, cctv_info = cctv_transform_auto(view, scene.cctv_points(), args, scene.CCTV_FROM)
        su.add_views(sess, ego.actor, cctv_tf)
        world.tick()
        ego.start()
        st = {'trigger': None, 'stop': None, 'last_ok': {}}
        tracks = []
        # Phase 2 timing: the ego no longer waits, so start the scene clock when the ego - driving at its reduced
        # speed - is key_t seconds away from a point VIEW_GAP m before the key moment's spot.
        key_t, key_a = scene.key()
        ego.plan_key(key_t, key_a, SceneCls.VIEW_GAP)
        scene.ego = ego
        if hasattr(scene, 'last_key_a'):        # composite scene: stay slow until past its last event
            ego.slow_until_s = ego.route_s(site.lane_point(scene.last_key_a()).transform.location) + ego.PASS

        def step(i):
            if st['trigger'] is None and (ego.route_s() >= ego.trigger_s
                                          or i > ctx.ticks(60.0)):
                st['trigger'] = i
                st['stop'] = i + ctx.ticks(scene.after_s() if hasattr(scene, 'after_s') else SceneCls.AFTER)
            t = None if st['trigger'] is None else i - st['trigger']
            _GUARD['tick'] = i
            text = scene.update(i, t)
            # launch guard (2026-10-20): walker-walker collisions in crowds can make the physics fling a pedestrian
            # (20-30 m/s, or up and sideways) into the road; the fastest scripted run is 6 m/s, so a walker above
            # 6.5 m/s or rising faster than 1.5 m/s is put back where it was
            for _, a in scene.tracked:
                if not a.type_id.startswith('walker.') or a.id in _SCRIPTED:
                    continue
                loc = a.get_location()
                v = a.get_velocity()
                prev = st['last_ok'].get(a.id)
                flung = su.speed(a) > 6.5 or v.z > 1.5      # (not z jumps: KerbHelper and Carry move walkers up)
                if flung and prev is not None:
                    a.set_location(st['last_ok'][a.id])
                    st['launches'] = st.get('launches', 0) + 1
                else:
                    st['last_ok'][a.id] = loc
            ego.step(t, ctx.ticks(SceneCls.HOLD), scene.hazards())
            row = []
            for role, a in scene.tracked + [('ego', ego.actor)]:
                l = a.get_location()
                row.append([role, round(l.x, 2), round(l.y, 2), round(l.z, 2), round(su.speed(a), 2)])
            tracks.append(row)
            return f'{args.variant} t={i / fps:5.1f}s {text or ""} ego={ego.state}'

        n = su.record_loop(sess, args, out_dir, int(args.duration * fps), step,
                           f'{SceneCls.NAME} [{args.variant}] seed {args.seed}',
                           should_stop=lambda i: st['stop'] is not None and i >= st['stop'])
        cam_meta = {name: su.camera_meta(c, args) for name, (c, _) in sess.cameras.items()}
        lights_scaled = getattr(sess, 'lights_scaled', None)
        if getattr(args, 'boxes', False) and not args.preview:      # scene role names (thief, victim, ...) in boxes.json
            su.extras.set_roles(out_dir, {a.id: role for role, a in scene.tracked + [('ego', ego.actor)]})

    if args.preview:
        print(f'[preview] stills in {out_dir}')
        return
    start, end = (scene.ev_start, scene.ev_end) if scene.anomaly else (None, None)
    if start is not None and end is None:
        end = n - 1
    meta = {
        'scene': SceneCls.NAME, 'category': SceneCls.CATEGORY, 'variant': args.variant, 'seed': args.seed,
        'town': args.town, 'site': args.site, 'weather': weather, **su.timing_meta(args),
        'red_light_scale': args.red_scale, 'lights_scaled': lights_scaled, 'views': list(cam_meta), 'cameras': cam_meta,
        **ego.meta(), 'site_s_mid': round(site.s_mid, 1), 'event_side': site.side, 'event_mirrored': mirrored,
        'walker_launches_reset': st.get('launches', 0),
        'walker_unstuck_steps': _GUARD.get('unstuck', 0),
        **cctv_info,
        'trigger_frame': st['trigger'], 'key_moment_s': round(key_t, 2), 'key_moment_a': round(key_a, 1),

        'description': scene.DESCRIPTION[args.variant],
        'track_format': '[role, x, y, z, speed_mps] per tracked actor', **scene.meta(),
    }
    if actor_manifest is not None:
        meta['actor_types'] = actor_manifest
    p = su.write_labels(out_dir, meta, n, start, end, tracks)
    print(f'[{SceneCls.NAME}] wrote {n} frames, anomaly={start}-{end}, labels -> {p}')
