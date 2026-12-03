"""bike_collision (2026-10-29): a collision involving a bicycle. Made for the test set only (an open-set anomaly
type unseen in training). Two versions, by seed parity (override with --mode):

bike_ped (even seeds)
  Anomaly : a pedestrian crosses mid-block; an oncoming cyclist does not brake and hits them. The pedestrian falls
            in the road; the bike (with its rider) tips over and slides.
  Nominal : the same pedestrian and cyclist; the cyclist brakes, waits, and rides on after the pedestrian has passed.
car_bike (odd seeds)
  Anomaly : a cyclist rides toward the ego along the outer edge of the oncoming lane; a faster car comes up behind
            and rear-ends it. The bike tips over and slides ahead; the car brakes to a stop behind it.
  Nominal : the same cyclist and car; the car slows down and follows the cyclist.
Label     : anomaly from the impact to the end of the clip.

Built on vehicle_pedestrian_collision.py: the bike and the car drive explicit paths in the oncoming lane (traced
back from the impact spot) with speed synchronisation, so the impact happens at the planned spot in front of the
ego. No physics contact: at the impact the actors go kinematic (car: braking along its path; bike: BikeFall, a
roll onto its side while sliding; pedestrian: kit.Fall), as physics-off actors launch cars that touch them.

Run (CARLA server on localhost:2000)
  python3 bike_collision.py --seed 10 --variant anomaly --view both --frames none --no-display
  python3 bike_collision.py --seed 11 --mode car_bike --preview
"""
import math

import carla

import kit
import scene_utils as su


class BikeFall:
    """A bike (with its rider) knocked over: physics off, it slides `slide` m along `direction` decelerating
    evenly to rest over `ticks`, rolls onto its side (`side` +1 / -1) in the first `tip` ticks and spins a little.
    Raised `lift` m while lying, so the handlebars do not sink into the road (it rolls about its ground origin)."""

    def __init__(self, bike, direction, slide, ticks, tip, side, spin=20.0, lift=0.3):
        self.b, self.d, self.slide, self.n, self.tip, self.side = bike, direction, slide, max(1, ticks), max(1, tip), side
        self.spin, self.lift, self.k = spin, lift, 0
        tf = bike.get_transform()
        self.loc0, self.yaw0 = tf.location, tf.rotation.yaw
        bike.set_simulate_physics(False)

    def update(self):
        if self.k > max(self.n, self.tip):
            return True
        q = 1.0 - (1.0 - min(1.0, self.k / self.n)) ** 2
        e = math.sin(min(1.0, self.k / self.tip) * math.pi / 2)
        loc = carla.Location(self.loc0.x + self.d.x * self.slide * q, self.loc0.y + self.d.y * self.slide * q,
                             self.loc0.z + self.lift * e)
        self.b.set_transform(carla.Transform(loc, carla.Rotation(roll=self.side * 85.0 * e,
                                                                 yaw=self.yaw0 + self.side * self.spin * q)))
        self.k += 1
        return False


class BikeCollision(kit.Scene):
    NAME = CATEGORY = 'bike_collision'
    WEATHERS = ['ClearNoon', 'CloudySunset', 'WetNoon', 'CloudyNoon', 'ClearSunset']
    AFTER = 22.0
    ONCOMING, CLEAR_OPP_LANE = 0, True     # the scripted bike / car use the oncoming lane
    LAYOUTS = [('right', False), ('left', False)]   # placed by OpenDRIVE s: never mirrored
    ALLOW_STREET = True                    # the pedestrian crosses the street
    DESCRIPTION = {'anomaly': 'a collision involving a bicycle: a cyclist hits a crossing pedestrian, or a car '
                              'rear-ends a cyclist; the bike tips over',
                   'nominal': 'a cyclist rides along the oncoming lane; it yields to a crossing pedestrian, or a car '
                              'follows it at a distance'}
    REACT, DECEL = 0.35, 7.0      # car driver reaction after the impact (s), braking deceleration (m/s2)
    BIKE_EDGE = 0.75              # bike line: this far from the oncoming lane centre toward its outer edge (m)

    @staticmethod
    def add_args(ap):
        ap.add_argument('--mode', choices=['auto', 'bike_ped', 'car_bike'], default='auto',
                        help='auto: bike_ped for even seeds, car_bike for odd seeds')

    def randomize(self):
        r = self.rng
        self.cross_a = r.uniform(1.0, 4.0)         # impact spot (along the road)
        self.v_ped = r.uniform(1.2, 1.5)
        self.v_bike = r.uniform(17.0, 22.0) / 3.6
        self.v_car = r.uniform(38.0, 46.0) / 3.6
        self.wait = r.uniform(1.0, 2.5)             # bike_ped: the pedestrian waits at the kerb
        self.ride_t = r.uniform(4.5, 6.0)           # car_bike: lead to the impact (s)
        self.lead = r.uniform(0.5, 1.2)
        self.side = r.choice([-1, 1])               # which way the bike tips
        self.ped_bp = kit.pick_walkers(self.ctx, 'adult', 1)[0]
        self.bike_id = r.choice(kit.BIKES)
        self.car_id = r.choice(kit.car_pool(self.ctx.world))
        m = self.ctx.args.mode
        self.mode = m if m != 'auto' else ('car_bike' if self.ctx.args.seed % 2 else 'bike_ped')

    # ── paths in the oncoming lane ──
    def _lane_path(self, back_m, fwd_m, edge):
        """Points every 1 m along the oncoming lane, from back_m before the impact spot to fwd_m past it, shifted
        `edge` m toward the lane's outer (right-hand) edge. Returns (points, index of the impact spot)."""
        w0 = self.cross_wp
        back, w = [], w0
        for _ in range(int(back_m)):
            pv = w.previous(1.0)
            if not pv:
                break
            w = pv[0]
            back.append(w)
        fwd, w = [], w0
        for _ in range(int(fwd_m)):
            nx = w.next(1.0)
            if not nx:
                break
            w = nx[0]
            fwd.append(w)
        pts = []
        for wp in list(reversed(back)) + [w0] + fwd:
            rv = wp.transform.get_right_vector()
            pts.append(wp.transform.location + carla.Location(rv.x * edge, rv.y * edge, 0.0))
        return pts, len(back)

    def _spawn(self, bp_id, pts, k, color=True):
        bp = self.ctx.world.get_blueprint_library().find(bp_id)
        if color and bp.has_attribute('color'):
            bp.set_attribute('color', '%d,%d,%d' % tuple(self.rng.randint(10, 245) for _ in range(3)))
        p0, p1 = pts[k], pts[min(k + 1, len(pts) - 1)]
        yaw = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x))
        a = self.ctx.world.try_spawn_actor(bp, carla.Transform(p0 + carla.Location(z=0.4), carla.Rotation(yaw=yaw)))
        if a is None:
            raise RuntimeError(f'{bp_id} could not be spawned')
        self.ctx.sess.register(a)
        return a

    def setup(self):
        s = self.site
        if s.opp_lane is None:
            raise RuntimeError('site has no oncoming lane')
        self.cross_wp = s.cmap.get_waypoint_xodr(s.road, s.opp_lane, s.s_mid + self.cross_a)
        edge = min(self.BIKE_EDGE, self.cross_wp.lane_width / 2.0 - 0.6)
        if self.mode == 'bike_ped':
            self.ped = kit.spawn_walker(self.ctx, self.ped_bp, s.at(self.cross_a, -0.7), kit.yaw_of(s.to_road))
            # the bike's line, from the pedestrian's kerb; the pedestrian's time to reach it sets the run-up
            self.bike_path, self.bike_i = self._lane_path(60, 100, edge)
            self.line_kd = s.kerb_dist(self.bike_path[self.bike_i])
            eta = self.lead + self.wait + (self.line_kd + 0.7) / self.v_ped
            # run-up at the bike's own speed, plus slack: it waits parked until it is needed
            k0 = max(0, self.bike_i - int(self.v_bike * eta + 6.0))
            self.bike = self._spawn(self.bike_id, self.bike_path, k0, color=False)
            self.tracked = [('pedestrian', self.ped), ('bike', self.bike)]
            self.idler = kit.Idler(self.ctx, self.ped, self.cross_a, -1.4, self.ctx.args.seed * 7919 + 17,
                                   span=(0.8, 1.8))
            self.spot = s.at(self.cross_a, -0.7)
        else:
            run_bike = self.v_bike * self.ride_t + 4.0
            run_car = self.v_car * (self.ride_t - 1.5) + 6.0     # the car starts moving later, catches up
            self.bike_path, self.bike_i = self._lane_path(max(run_bike, run_car) + 12.0, 100, edge)
            self.car_path, self.car_i = self._lane_path(max(run_bike, run_car) + 12.0, 100, 0.0)
            self.bike = self._spawn(self.bike_id, self.bike_path, max(0, self.bike_i - int(run_bike)), color=False)
            self.car = self._spawn(self.car_id, self.car_path, max(0, self.car_i - int(run_car)))
            su.lights_for(self.car, self.ctx.weather_p)
            self.tracked = [('bike', self.bike), ('car', self.car)]
            self.car_state = 'parked'
        self.cum = {}
        self.bike_state, self.fall, self.bike_fall = 'parked', None, None
        self.v_state = {}                           # commanded speeds by role (see _drive)

    # ── driving helpers ──
    def _cum(self, pts):
        key = id(pts)
        if key not in self.cum:
            c = [0.0]
            for p0, p1 in zip(pts, pts[1:]):
                c.append(c[-1] + su.dist2d(p0, p1))
            self.cum[key] = c
        return self.cum[key]

    @staticmethod
    def _index(pts, loc):
        return min(range(len(pts)), key=lambda k: su.dist2d(pts[k], loc))

    def _to_spot(self, pts, spot_i, actor):
        """Path metres from the actor to the impact spot (negative once past it)."""
        c = self._cum(pts)
        return c[spot_i] - c[self._index(pts, actor.get_location())]

    ACCEL = {'bike': (2.5, 4.0), 'car': (4.0, 7.0)}   # speed ramp up / down (m/s2)

    def _drive(self, actor, pts, v_cmd, look=6, thr_max=0.85):
        """Pure pursuit steering along pts; the speed is set directly from a speed the scene keeps (ramped by ACCEL);
        v_cmd <= 0 brakes to a stop. Under throttle the bike stood ~1.5 s and then needed ~5 s to reach 6.8 m/s, and
        the car reached the cyclist 2 s late, so neither arrival could be timed. (Ramping the *measured* speed never
        got going: friction ate each small step.)"""
        tf = actor.get_transform()
        f = tf.get_forward_vector()
        k = self._index(pts, tf.location)
        tgt = pts[min(k + look, len(pts) - 1)]
        dx, dy = tgt.x - tf.location.x, tgt.y - tf.location.y
        steer = max(-1.0, min(1.0, math.degrees(math.atan2(f.x * dy - f.y * dx, f.x * dx + f.y * dy)) / 40.0))
        role = 'bike' if actor is self.bike else 'car'
        up, down = self.ACCEL[role]
        dt, spd = self.ctx.args.sim_dt, self.v_state.get(role, 0.0)
        v = spd + max(-down * dt, min(up * dt, max(0.0, v_cmd) - spd))
        self.v_state[role] = v
        actor.apply_control(carla.VehicleControl(throttle=0.0, steer=steer, brake=1.0 if v < 0.05 else 0.0))
        if v >= 0.05:
            actor.set_target_velocity(carla.Vector3D(f.x * v, f.y * v, 0.0))

    @staticmethod
    def _rel(actor, loc):
        """(ahead, lateral) of loc in the actor's frame."""
        tf = actor.get_transform()
        f, a = tf.get_forward_vector(), tf.location
        dx, dy = loc.x - a.x, loc.y - a.y
        return dx * f.x + dy * f.y, -dx * f.y + dy * f.x

    def _bike_fall(self, slide, v=None):
        """v: speed the bike is thrown at (the car's when rear-ended), decelerating evenly to rest."""
        f = self.bike.get_transform().get_forward_vector()
        v = max(v if v is not None else su.speed(self.bike), 2.0)
        self.bike_fall = BikeFall(self.bike, carla.Vector3D(f.x, f.y, 0.0), slide, self.ctx.ticks(2.0 * slide / v),
                                  self.ctx.ticks(0.55), self.side)

    # car kinematic braking after the impact (vehicle_pedestrian_collision)
    def _kin_start(self):
        cl = self.car.get_location()
        k = self._index(self.car_path, cl)
        v0 = self.v_state.get('car', su.speed(self.car))
        tf = self.car.get_transform()
        p = self.car_path[k]
        self.kin = {'v': v0, 's': self._cum(self.car_path)[k], 'dx': cl.x - p.x, 'dy': cl.y - p.y, 'dz': cl.z - p.z,
                    'pitch': tf.rotation.pitch, 'roll': tf.rotation.roll,
                    'stop_d': v0 * self.REACT + v0 * v0 / (2.0 * self.DECEL)}
        self.car.set_simulate_physics(False)

    def _kin_step(self, n):
        kn, dt, pts = self.kin, self.ctx.args.sim_dt, self.car_path
        cum = self._cum(pts)
        if n * dt > self.REACT:
            kn['v'] = max(0.0, kn['v'] - self.DECEL * dt)
        kn['s'] = min(kn['s'] + kn['v'] * dt, cum[-1])
        j = max(0, min(len(cum) - 2, next((m for m in range(len(cum) - 1) if cum[m + 1] >= kn['s']), len(cum) - 2)))
        p0, p1 = pts[j], pts[j + 1]
        u = (kn['s'] - cum[j]) / max(cum[j + 1] - cum[j], 1e-6)
        x, y, z = (p0.x + (p1.x - p0.x) * u, p0.y + (p1.y - p0.y) * u, p0.z + (p1.z - p0.z) * u)
        yaw = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x))
        self.car.set_transform(carla.Transform(carla.Location(x + kn['dx'], y + kn['dy'], z + kn['dz']),
                                               carla.Rotation(pitch=kn['pitch'], yaw=yaw, roll=kn['roll'])))

    # ── timeline ──
    def update(self, i, t):
        if self.bike_fall is not None:
            self.bike_fall.update()
        if self.mode == 'bike_ped':
            return self._update_bike_ped(i, t)
        return self._update_car_bike(i, t)

    def _update_bike_ped(self, i, t):
        s = self.site
        if t is None:
            self.idler.update(self.kerb, i)
            self._drive(self.bike, self.bike_path, 0)
            return 'wait'
        if not hasattr(self, 'cross_dir'):
            self.cross_dir = s.to_road_at(self.ped.get_location())
        cross_start = self.ctx.ticks(self.lead + self.wait)
        pl = self.ped.get_location()
        to_line = self.line_kd - s.kerb_dist(pl)            # > 0: the pedestrian has not reached the bike's line
        eta_ped = max(0, cross_start - t) / self.ctx.fps + max(0.0, to_line) / self.v_ped
        # aim at the pedestrian's own crossing line projected on the bike's path (on curved roads the lane point at
        # cross_a is not where they cross: the first test reached it 0.5 s early, slowed and missed by 1.4 m)
        d_bike = self._to_spot(self.bike_path, self._index(self.bike_path, pl), self.bike)
        if self.bike_state == 'parked' and d_bike / self.v_bike >= eta_ped - 1.2:      # ~1.2 s to get going
            self.bike_state = 'riding'
        # pedestrian (vehicle_pedestrian_collision): cross the whole street, then walk on along the far sidewalk
        if self.fall is not None:
            self.fall.update()
        elif t < cross_start:
            if kit.walk_to(self.ped, self.spot, 1.3, tol=0.3):
                kit.stand(self.ped, face=self.cross_dir)
        elif s.kerb_dist(pl) < s.road_width + 2.0:
            kit.walk(self.ped, self.cross_dir, self.v_ped)
            self.kerb.update(self.ped, self.cross_dir, i)
        else:
            ax = s.axis_at(pl)
            kit.walk(self.ped, carla.Vector3D(ax.x, ax.y, 0.0), self.v_ped)
        if self.bike_state == 'riding':
            v_cmd = max(3.5, min(7.0, (d_bike - 1.0) / max(eta_ped, 0.4))) if d_bike > 1.5 else self.v_bike
            ahead, lat = self._rel(self.bike, pl)
            reach = self.bike.bounding_box.extent.x + 0.6
            if self.anomaly and 0.0 < ahead < reach and abs(lat) < 1.0 and self.fall is None:
                f = self.bike.get_transform().get_forward_vector()
                v = su.speed(self.bike)
                throw = 0.8 + 0.25 * v                      # ~2 m at 18 km/h
                self.fall = kit.Fall(self.ctx, self.ped, carla.Vector3D(f.x, f.y, 0.0), ticks=self.ctx.ticks(0.6),
                                     slide=throw, arc=0.15, slide_ticks=self.ctx.ticks(2.0 * throw / max(v, 1.0)))
                self._bike_fall(1.6)
                self.mark_start(i)
                self.bike_state = 'down'
            elif not self.anomaly and 0.0 < ahead < 7.0 and abs(lat) < 1.6:
                self.bike_state = 'yield'
            else:
                self._drive(self.bike, self.bike_path, v_cmd, look=4, thr_max=0.8)
        if self.bike_state == 'yield':
            self._drive(self.bike, self.bike_path, 0)
            if to_line < -1.8:
                self.bike_state = 'riding_on'
        elif self.bike_state == 'riding_on':
            self._drive(self.bike, self.bike_path, self.v_bike, look=4, thr_max=0.8)
        elif self.bike_state == 'parked':
            self._drive(self.bike, self.bike_path, 0)
        return f'ped to_line={to_line:.1f} bike={self.bike_state} d={d_bike:.1f}'

    def _update_car_bike(self, i, t):
        if t is None:
            self._drive(self.bike, self.bike_path, 0)
            self._drive(self.car, self.car_path, 0)
            return 'wait'
        t_key = self.ctx.ticks(self.lead + self.ride_t)
        rem = max(t_key - t, 1) / self.ctx.fps                      # s to the planned impact
        d_bike = self._to_spot(self.bike_path, self.bike_i, self.bike)
        d_car = self._to_spot(self.car_path, self.car_i, self.car)
        if self.bike_state == 'parked' and t >= self.ctx.ticks(self.lead):
            self.bike_state = 'riding'
        if self.car_state == 'parked' and d_car / self.v_car >= rem - 2.0:      # ~2 s to get up to speed
            self.car_state = 'driving'
        if self.bike_state == 'riding':
            v_b = max(2.0, min(7.0, d_bike / rem)) if d_bike > 0 else self.v_bike
            self._drive(self.bike, self.bike_path, v_b, look=4, thr_max=0.8)
        elif self.bike_state == 'parked':
            self._drive(self.bike, self.bike_path, 0)
        ahead, lat = self._rel(self.car, self.bike.get_location())
        reach = self.car.bounding_box.extent.x + self.bike.bounding_box.extent.x + 0.25
        if self.car_state == 'driving':
            # aim at the bike itself: close the gap by the planned impact time (wherever the bike is then)
            v_c = max(3.0, min(16.0, su.speed(self.bike) + (ahead - reach) / rem)) if rem > 0.3 else self.v_car
            if self.anomaly and 0.0 < ahead < reach and abs(lat) < 1.3:
                self._kin_start()
                # shoved ahead at 1.3x the car's speed (at 1.0x the car, still at full speed for its reaction time,
                # ran ~1 m into the sliding bike), comes to rest 2.5 m past where the car stops
                self._bike_fall(self.kin['stop_d'] + 2.5, v=1.3 * self.kin['v'])
                self.mark_start(i)
                self.car_state, self.bike_state, self.k_brake = 'braking', 'down', i
            elif not self.anomaly and 0.0 < ahead < 14.0 and abs(lat) < 1.6:
                self.car_state = 'follow'
            else:
                self._drive(self.car, self.car_path, v_c)
        if self.car_state == 'follow':                           # keeps 8-10 m behind the cyclist
            v_c = su.speed(self.bike) + 0.25 * (ahead - 9.0)
            self._drive(self.car, self.car_path, max(0.0, min(self.v_car, v_c)) if ahead > 6.0 else 0)
        elif self.car_state in ('braking', 'stopped'):
            self._kin_step(i - self.k_brake)
            if self.kin['v'] <= 0.0:
                self.car_state = 'stopped'
        elif self.car_state == 'parked':
            self._drive(self.car, self.car_path, 0)
        return f'bike={self.bike_state} d={d_bike:.1f} car={self.car_state} gap={ahead:.1f}'

    def hazards(self):
        return [self.ped] if self.mode == 'bike_ped' else []

    def key(self):
        if self.mode == 'bike_ped':      # the pedestrian reaches the bike's line
            return self.lead + self.wait + (self.line_kd + 0.7) / self.v_ped, self.cross_a
        # the bike is thrown ~12 m toward the ego at the car's speed: plan the ego 10 m further back (~35 m) so it
        # sees the impact and the slide (at 25 m it passed the bike 2.2 s after the impact)
        return self.lead + self.ride_t, self.cross_a - 10.0

    def cctv_focus(self):
        # the impact spot, the vehicles' last metres before it and where the bike / pedestrian end up (both run
        # toward -a in the oncoming lane)
        rw = self.site.road_width
        if self.mode == 'bike_ped':
            return self.cross_a - 8.0, self.cross_a + 12.0, -1.5, rw
        # car_bike: the bike is thrown ~12-16 m on past the impact (the first framing, -14 m, cut the crash off;
        # -24..+10 m set the camera so far back that the crash was tiny)
        return self.cross_a - 18.0, self.cross_a + 6.0, 0.0, rw + 0.5

    def meta(self):
        m = {'collision_mode': self.mode, 'bike_model': self.bike_id, 'bike_speed_kmh': round(self.v_bike * 3.6, 1),
             'bike_tips_to': 'right' if self.side > 0 else 'left'}
        if self.mode == 'car_bike':
            m.update(car_model=self.car_id, car_speed_kmh=round(self.v_car * 3.6, 1))
        return m


if __name__ == '__main__':
    kit.run(BikeCollision)
