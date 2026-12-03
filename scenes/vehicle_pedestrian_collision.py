"""vehicle_pedestrian_collision: a pedestrian crossing mid-block is struck by an oncoming car, falls and lies
in the road; the car stops.

Ported from the phase-1 notebook car-person/car-person.ipynb and ped-2.ipynb (walker crossing, car with throttle 0.35-0.65,
then the car brakes and the walker 'falls' via WalkerBoneControl hips offset). Optimised: the fall is
kit.Fall (WalkerBoneControl does not exist in 0.9.16); the car's start is timed from the pedestrian's crossing
time so the conflict always happens at the same spot in front of the ego; the car follows its lane with a speed controller (works on curved roads) so
the run is reproducible; the nominal twin brakes in time and lets the pedestrian finish crossing.

Anomaly : pedestrian steps off the kerb and crosses in front of the stopped ego; an oncoming car does not brake,
          hits them at ~25-35 km/h; the pedestrian falls in the road, the car stops past them.
Nominal : same pedestrian and car; the car brakes, waits, and drives on after the pedestrian has crossed.
Label   : anomaly from the impact to the end of the clip.
"""
import math

import carla

import kit
import scene_utils as su


class VehPedCollision(kit.Scene):
    NAME = CATEGORY = 'vehicle_pedestrian_collision'
    WEATHERS = ['ClearNoon', 'WetNoon', 'CloudySunset', 'ClearSunset', 'FoggyNoon']
    AFTER, HOLD = 22.0, 30.0              # ego stays put until the end (person in the road)
    STOP_BACK = 12.0
    ONCOMING, CLEAR_OPP_LANE = 0, True     # the scripted car/bike uses the oncoming lane
    # the pedestrian crosses from either sidewalk; never mirrored (the car is placed by OpenDRIVE s in its lane)
    LAYOUTS = [('right', False), ('left', False)]
    ALLOW_STREET = True                    # the pedestrian has to cross the street
    DESCRIPTION = {'anomaly': 'a car hits a pedestrian crossing the street; the pedestrian falls in the road',
                   'nominal': 'a pedestrian crosses the street; an oncoming car brakes and waits, then drives on'}

    def randomize(self):
        r = self.rng
        self.cross_a = r.uniform(1.0, 4.0)
        self.v_ped = r.uniform(1.2, 1.5)
        self.v_car = r.uniform(25.0, 35.0) / 3.6
        self.car_a = self.cross_a + r.uniform(55.0, 70.0)
        self.wait = r.uniform(1.0, 2.5)                 # pedestrian waits at the kerb, looks
        self.lead = r.uniform(0.5, 1.2)
        self.ped_bp = kit.pick_walkers(self.ctx, 'adult', 1)[0]
        self.car_id = r.choice(kit.car_pool(self.ctx.world))

    def setup(self):
        s = self.site
        if s.opp_lane is None:
            raise RuntimeError('site has no oncoming lane')
        self.ped = kit.spawn_walker(self.ctx, self.ped_bp, s.at(self.cross_a, -0.7), kit.yaw_of(s.to_road))
        # the car drives an explicit path traced back from the crossing point (a spawn clamped at the road end sat
        # around a bend on Town05 road 24; following 'next' at junctions led away on Town02)
        self.cross_wp = s.cmap.get_waypoint_xodr(s.road, s.opp_lane, s.s_mid + self.cross_a)
        # run-up length from the pedestrian's timing: from the left kerb the car's lane is reached ~3 s sooner,
        # and a 55-70 m run-up forced the car to ~50 km/h and it missed (phase 2)
        kd = s.kerb_dist(self.cross_wp.transform.location)
        eta = self.lead + self.wait + (kd + 0.7) / self.v_ped
        self.car_a = min(self.car_a, self.cross_a + self.v_car * eta + 12.0)
        # explicit path: traced BACK from the crossing point (no junction branch choice), plus 30 m beyond it
        back_pts, w = [], self.cross_wp
        for _ in range(int(self.car_a - self.cross_a)):
            pv = w.previous(1.0)
            if not pv:
                break
            w = pv[0]
            back_pts.append(w)
        fwd_pts, w = [], self.cross_wp
        for _ in range(30):
            nx = w.next(1.0)
            if not nx:
                break
            w = nx[0]
            fwd_pts.append(w)
        self.path = [p.transform.location for p in reversed(back_pts)] + [self.cross_wp.transform.location] + \
                    [p.transform.location for p in fwd_pts]
        self.i_cross = len(back_pts)
        start = back_pts[-1] if back_pts else self.cross_wp
        bp = self.ctx.world.get_blueprint_library().find(self.car_id)
        if bp.has_attribute('color'):
            bp.set_attribute('color', '%d,%d,%d' % tuple(self.rng.randint(10, 245) for _ in range(3)))
        self.car = self.ctx.world.try_spawn_actor(bp, carla.Transform(start.transform.location + carla.Location(z=0.4),
                                                                      start.transform.rotation))
        if self.car is None:
            raise RuntimeError('oncoming car could not be spawned')
        self.ctx.sess.register(self.car)
        su.lights_for(self.car, self.ctx.weather_p)
        self.tracked = [('pedestrian', self.ped), ('car', self.car)]
        self.fall, self.car_state = None, 'parked'
        self.lane_kd = s.kerb_dist(self.cross_wp.transform.location)     # oncoming lane centre (from the kerb)
        # phase 2c: stroll near the crossing spot until the trigger, then walk back to it (own RNG stream)
        self.idler = kit.Idler(self.ctx, self.ped, self.cross_a, -1.4, self.ctx.args.seed * 7919 + 17, span=(0.8, 1.8))
        self.spot = s.at(self.cross_a, -0.7)

    def _path_index(self, loc):
        return min(range(len(self.path)), key=lambda k: su.dist2d(self.path[k], loc))

    def _drive(self, v_cmd):
        """Pure pursuit on the explicit path + P speed control; v_cmd <= 0 brakes."""
        if v_cmd <= 0:
            self.car.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            return
        tf = self.car.get_transform()
        k = self._path_index(tf.location)
        tgt = self.path[min(k + 6, len(self.path) - 1)]
        f = tf.get_forward_vector()
        dx, dy = tgt.x - tf.location.x, tgt.y - tf.location.y
        ang = math.degrees(math.atan2(f.x * dy - f.y * dx, f.x * dx + f.y * dy))
        spd = su.speed(self.car)
        if spd < v_cmd:
            ctl = carla.VehicleControl(throttle=min(0.85, 0.4 + 0.2 * (v_cmd - spd)), steer=max(-1.0, min(1.0, ang / 40.0)))
        else:
            ctl = carla.VehicleControl(throttle=0.0, brake=min(0.6, 0.15 * (spd - v_cmd)),
                                       steer=max(-1.0, min(1.0, ang / 40.0)))
        self.car.apply_control(ctl)

    REACT, DECEL = 0.35, 7.0      # driver reaction after the impact (s), braking deceleration (m/s2)

    def _kin_start(self, cl, k):
        """Car physics off at the impact; it keeps its offset from the path and its height above it."""
        v0 = su.speed(self.car)
        cum = [0.0]
        for p0, p1 in zip(self.path, self.path[1:]):
            cum.append(cum[-1] + su.dist2d(p0, p1))
        tf = self.car.get_transform()
        self.kin = {'v': v0, 's': cum[k], 'cum': cum, 'dx': cl.x - self.path[k].x, 'dy': cl.y - self.path[k].y,
                    'dz': cl.z - self.path[k].z, 'pitch': tf.rotation.pitch, 'roll': tf.rotation.roll,
                    'stop_d': v0 * self.REACT + v0 * v0 / (2.0 * self.DECEL)}
        self.car.set_simulate_physics(False)

    def _kin_step(self, n):
        kn, dt = self.kin, self.ctx.args.sim_dt
        if n * dt > self.REACT:
            kn['v'] = max(0.0, kn['v'] - self.DECEL * dt)
        kn['s'] = min(kn['s'] + kn['v'] * dt, kn['cum'][-1])
        cum = kn['cum']
        j = max(0, min(len(cum) - 2, next((m for m in range(len(cum) - 1) if cum[m + 1] >= kn['s']), len(cum) - 2)))
        p0, p1 = self.path[j], self.path[j + 1]
        u = (kn['s'] - cum[j]) / max(cum[j + 1] - cum[j], 1e-6)
        x, y, z = (p0.x + (p1.x - p0.x) * u, p0.y + (p1.y - p0.y) * u, p0.z + (p1.z - p0.z) * u)
        yaw = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x))
        self.car.set_transform(carla.Transform(carla.Location(x + kn['dx'], y + kn['dy'], z + kn['dz']),
                                               carla.Rotation(pitch=kn['pitch'], yaw=yaw, roll=kn['roll'])))

    def update(self, i, t):
        s = self.site
        if t is None:
            self.idler.update(self.kerb, i)
            self._drive(0)
            return 'wait'
        if not hasattr(self, 'cross_dir'):
            self.cross_dir = s.to_road_at(self.ped.get_location())
        cross_start = self.ctx.ticks(self.lead + self.wait)
        pl, cl = self.ped.get_location(), self.car.get_location()
        to_lane = self.lane_kd - s.kerb_dist(pl)            # > 0: pedestrian not yet at the car's lane centre
        k = self._path_index(cl)
        d_path = max(0.0, (self.i_cross - k) * 1.0)          # path metres from the car to the crossing
        eta_ped = max(0, cross_start - t) / self.ctx.fps + max(0.0, to_lane) / self.v_ped
        if self.car_state == 'parked' and d_path / self.v_car >= eta_ped - 1.2:    # 1.2 s for accelerating
            self.car_state = 'driving'
        # pedestrian: cross the whole street onto the far sidewalk, then walk on along it (standing at the far
        # kerb edge, a left-side crosser was clipped by the ego later)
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
        tf = self.car.get_transform()
        f = tf.get_forward_vector()
        dx, dy = pl.x - cl.x, pl.y - cl.y
        ahead, lat = dx * f.x + dy * f.y, -dx * f.y + dy * f.x
        gap = su.dist2d(pl, cl)
        if self.car_state == 'driving':
            # speed synchronisation: arrive at the crossing when the pedestrian reaches the lane centre
            v_sync = (d_path - 2.0) / max(eta_ped, 0.4) if k < self.i_cross else self.v_car
            v_cmd = max(3.0, min(15.0, v_sync))
            if self.anomaly and 0.0 < ahead < 3.2 and abs(lat) < 1.4 and self.fall is None:
                # 2026-10-21: no physical contact - the car brakes kinematically along its path and the pedestrian is
                # thrown forward to land ~1.5 m in front of where the car stops (anomaly_001/005: the car rode onto
                # the lying, physics-off body and was launched 2.3-2.8 m up)
                self._kin_start(cl, k)
                # thrown at the car's speed, decelerating evenly to rest (throw ~stop distance + 1.5 m); tumbles to
                # lying in 0.6 s (a 0.8 s throw looked like the body flew ahead at 15-20 m/s)
                throw = self.kin['stop_d'] + 1.5
                self.fall = kit.Fall(self.ctx, self.ped, f, ticks=self.ctx.ticks(0.6), slide=throw, arc=0.4,
                                     slide_ticks=self.ctx.ticks(2.0 * throw / max(self.kin['v'], 1.0)))
                self.mark_start(i)
                self.car_state, self.k_brake = 'braking', i
            elif not self.anomaly and 0.0 < ahead < 9.0 and abs(lat) < 2.0:
                self.car_state = 'yield'
            self._drive(v_cmd if self.car_state == 'driving' else 0)
        elif self.car_state in ('braking', 'stopped'):
            self._kin_step(i - self.k_brake)
            if self.kin['v'] <= 0.0:
                self.car_state = 'stopped'
        elif self.car_state == 'yield':
            self._drive(0)
            if to_lane < -2.6:
                self.car_state = 'driving_on'
        elif self.car_state == 'driving_on':
            self._drive(self.v_car)
        else:
            self._drive(0)
        return f'ped to_lane={to_lane:.1f} car={self.car_state} gap={gap:.1f}'

    def hazards(self):
        return [self.ped]

    def meta(self):
        return {'car_model': self.car_id, 'car_speed_kmh': round(self.v_car * 3.6, 1)}

    def cctv_focus(self):
        # the crossing (kerb to kerb) and the car's last metres before the impact
        # 2026-10-21: 4 m more toward where the pedestrian is thrown (-16 m set the Town01 camera so far back that
        # the impact was tiny)
        return self.cross_a - 10.0, self.cross_a + 12.0, -1.5, self.site.road_width

    def key(self):
        return self.lead + self.wait + (self.lane_kd + 0.7) / self.v_ped, self.cross_a   # kerb -> car's lane centre


if __name__ == '__main__':
    kit.run(VehPedCollision)
