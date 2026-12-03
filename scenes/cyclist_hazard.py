"""cyclist_hazard: an oncoming cyclist rides unsteadily along the far kerb and stumbles (phase 2c, 2026-10-21:
most clips keep the stumbling at the kerb / shoulder; only a few let it reach the street).

Ported from the phase-1 notebook bike-bag/scenario3.ipynb (drunk cyclist: alternating steer 0.2-0.3 every 0.3 s with throttle
jitter) and scenario2.ipynb (bike swerves with full steer in front of a braking car). Optimised: the weave is a
seeded offset profile around the lane line (the notebook's open-loop steering drifted off the road), the
swerve targets the ego's lane, bike IDs instead of list indices, and a nominal twin riding straight.

Anomaly : the cyclist approaches in the oncoming lane right along the far kerb (gutter / shoulder line) and
          stumbles hard but controlled: it swerves back and forth between the kerb and 1.2-2.3 m out into the
          road (like the children in child_chase_game), with sharp steering jerks it catches and speed surges, then a near-fall - a hard brake against the kerb, a stop of
          1.2-2.2 s - and it rides off unsteadily, still by the kerb.
          Street variant (seeds 3 and 6 of every 10, i.e. 2 in 10): mid-stumble it lurches ~2.6 m out into the road
          (on 2-lane roads to about the centre line; the ego brakes if needed), stays out 0.25-1 s and swerves back to
          the kerb - about 2-5 s on the road in all (user, 2026-10-21: "it can be 1-5 s on the road, but should not be too
          much"; it used to stop in the ego's lane for 9-19 s) - then carries on stumbling along the kerb.
Nominal : the same cyclist rides straight along the far kerb past the ego.
Label   : anomaly from the first wobble to the end of the clip.
"""
import math

import kit


class CyclistHazard(kit.Scene):
    NAME = CATEGORY = 'cyclist_hazard'
    WEATHERS = ['CloudyNoon', 'ClearSunset', 'WetCloudyNoon', 'ClearNoon', 'SoftRainSunset']
    AFTER, HOLD = 22.0, 30.0
    STOP_BACK = 12.0
    ONCOMING, CLEAR_OPP_LANE = 0, True     # the scripted car/bike uses the oncoming lane
    LAYOUTS = [('right', False)]           # an oncoming cyclist swerving into the ego lane: fixed geometry
    STREET_SEEDS = (3, 6)                  # seed % 10: the stumble reaches the street (2 in 10 clips)
    DESCRIPTION = {'anomaly': 'an oncoming cyclist weaves erratically and swerves into the lane in front of the car',
                   'nominal': 'an oncoming cyclist rides straight in its lane past the car'}

    def randomize(self):
        r = self.rng
        self.bike_id = r.choice(kit.BIKES)
        self.kmh = r.uniform(13.0, 17.0) * 1.2      # 2026-10-21: 20 % faster (user)
        self.start_a = r.uniform(32.0, 40.0)
        self.weave_amp = r.uniform(0.6, 1.1)
        self.weave_hz = r.uniform(0.35, 0.55)
        self.swerve_a = r.uniform(5.0, 9.0)
        self.lead = r.uniform(0.3, 1.0)
        # phase 2c (drawn last): the stumble profile - steering jerks (start s, length s, steer), speed per second
        t, sg, self.jerks = r.uniform(0.6, 1.2), r.choice([-1, 1]), []
        while t < 30.0:
            self.jerks.append((t, r.uniform(0.18, 0.4), sg * r.uniform(0.12, 0.3)))
            t += r.uniform(0.7, 1.6)
            sg = -sg if r.random() < 0.75 else sg
        self.speed_f = [r.uniform(0.5, 1.15) for _ in range(40)]
        self.fall_stop = r.uniform(1.2, 2.2)
        self.street = self.ctx.args.seed % 10 in self.STREET_SEEDS
        self.fall_a = self.swerve_a + 6.0       # the near-fall happens here (kerb variant)
        self.out_s = r.uniform(0.5, 2.0)        # street variant: time held out on the road before swerving back
        # 2026-10-21 b: back-and-forth swerves between the kerb and the road (out m, s held out, s held at the kerb)
        self.legs = [(r.uniform(1.2, 2.3), r.uniform(0.2, 0.6), r.uniform(0.4, 1.2)) for _ in range(30)]

    def setup(self):
        s = self.site
        if s.opp_lane is None:
            raise RuntimeError('site has no oncoming lane')
        opp = s.cmap.get_waypoint_xodr(s.road, s.opp_lane, min(s.road_len - 1.0, s.s_mid + self.start_a))
        self.start_a = s.along(opp.transform.location)
        self.d_opp = s.kerb_dist(opp.transform.location) + 0.6     # right-hand side of the oncoming lane
        # far gutter line: the outer edge of the outermost lane on the oncoming side (the far kerb, or the shoulder /
        # parking edge; multi-lane roads: Town03/05/10HD), bike half-width in. d_center: the centre line.
        out = opp
        r = opp.get_right_lane()
        while r is not None and r.lane_type != kit.carla.LaneType.Sidewalk and r.lane_id * opp.lane_id > 0:
            out, r = r, r.get_right_lane()
        self.d_kerb = s.kerb_dist(out.transform.location) + out.lane_width / 2.0 - 0.55
        self.d_center = s.kerb_dist(opp.transform.location) - opp.lane_width / 2.0
        self.d_opp = self.d_kerb
        self.d_ego = s.kerb_dist(s.lane.transform.location)
        self.bike = self.ctx.world.try_spawn_actor(
            self.ctx.world.get_blueprint_library().find(self.bike_id),
            kit.carla.Transform(s.at(self.start_a, self.d_opp, 0.3), kit.carla.Rotation(yaw=kit.yaw_of(s.axis) + 180)))
        if self.bike is None:
            raise RuntimeError('bike could not be spawned')
        self.ctx.sess.register(self.bike)
        # (0.8: a hard-swerving bike bleeds speed - with the default 0.7 the stumble gained only ~12 % from the 20 %
        # faster target, with 0.95 ~40 %)
        self.rider = kit.Rider(self.ctx, self.bike, self.kmh, max_thr=0.8)
        self.tracked = [('bike', self.bike)]
        self.phase, self.k = 'wait', 0

    def update(self, i, t):
        s = self.site
        if self.phase == 'wait':
            self.rider.drive(self.d_opp, brake=True, direction=-1.0)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase, self.k = 'ride', 0
                self.mark_start(i)
            return self.phase
        self.k += 1
        a = s.along(self.bike.get_location())
        if not self.anomaly:
            self.rider.drive(self.d_kerb, direction=-1.0)
            return 'straight'
        t = self.k / self.ctx.fps
        if self.phase == 'ride':                   # swerving back and forth between the kerb and the road
            line, steer, kmh = self._stumble(t)
            self.rider.drive(line, kmh=kmh, weave_steer=steer, direction=-1.0)
            if self.street and a < self.swerve_a + 10.0:
                self.phase = 'swerve'
            elif not self.street and a < self.fall_a:
                self.phase, self.k_fall = 'fall', self.k
        elif self.phase == 'fall':                 # near-fall: jerk toward the kerb, hard brake, stop at the kerb
            stopped = (self.k - self.k_fall) > self.ctx.ticks(0.4)
            self.rider.drive(self.d_kerb + 0.15, brake=stopped, weave_steer=0.0 if stopped else 0.35 * self.jerks[0][2] /
                             abs(self.jerks[0][2]), direction=-1.0)
            if stopped and kit.su.speed(self.bike) < 0.2:
                self.phase, self.k_fall = 'down', self.k
        elif self.phase == 'down':
            self.rider.drive(self.d_kerb, brake=True, direction=-1.0)
            if self.k - self.k_fall >= self.ctx.ticks(self.fall_stop):
                self.phase, self.k_fall = 'restart', self.k
        elif self.phase == 'restart':              # rides off unsteadily, still by the kerb
            tr = (self.k - self.k_fall) / self.ctx.fps
            line, steer, _ = self._stumble(t, scale=0.6)
            self.rider.drive(line, kmh=min(self.kmh * 0.8, 5.0 + 2.5 * tr), weave_steer=0.6 * steer, direction=-1.0)
        elif self.phase == 'swerve':               # street variant: a ~2.6 m lurch out into the road (2-lane roads:
            out = max(self.d_center - 0.6, self.d_kerb - 2.6)   # to about the centre line), held 0.25-1 s
            self.rider.drive(out - 2.0, kmh=self.kmh * 0.8, direction=-1.0)   # aim past it: a decisive lurch
            if s.kerb_dist(self.bike.get_location()) < out:
                self.k_out = getattr(self, 'k_out', self.k)
                if self.k - self.k_out >= self.ctx.ticks(0.5 * self.out_s):
                    self.phase = 'back'
        elif self.phase == 'back':                 # swerve back to the kerb, then carry on stumbling there
            self.rider.drive(self.d_kerb + 1.5, kmh=self.kmh * 0.8, direction=-1.0)   # (aim past the kerb line)
            if s.kerb_dist(self.bike.get_location()) > self.d_kerb - 0.9:
                self.phase, self.k_fall = 'restart', self.k
        return self.phase

    def _stumble(self, t, scale=1.0):
        """(line to steer for, open-loop steer jerk, speed km/h) at t s into the stumble. 2026-10-21 b (user: "stumble
        even harder, go back and forth between the kerb/shoulder and the road a bit, like child_chase_game"): legs
        alternate between the kerb and 1.2-2.3 m (x scale) out into the road. Each leg aims past its line so the
        swerve is decisive, then holds briefly (0.2-0.6 s out, 0.4-1.2 s at the kerb). On top: steering jerks the
        rider catches, and the speed surging / sagging second by second."""
        if not hasattr(self, 'leg'):
            self.leg, self.going_out, self.hold = 0, False, self.ctx.ticks(1.0)   # 1 s along the kerb first
        out_m, hold_out, hold_in = self.legs[self.leg % len(self.legs)]
        out_m *= scale
        kd = self.site.kerb_dist(self.bike.get_location())
        if self.hold > 0:                          # holding the line just reached
            self.hold -= 1
            line = self.d_kerb - out_m if self.going_out else self.d_kerb
            if self.hold == 0:
                self.going_out = not self.going_out
                if self.going_out:
                    self.leg += 1
        elif self.going_out:                       # lurch out: aim 2.5 m past the line
            line = self.d_kerb - out_m - 2.5
            if kd < self.d_kerb - out_m:
                self.hold = self.ctx.ticks(hold_out)
        else:                                      # swerve back: aim past the kerb line
            line = self.d_kerb + 2.5
            if kd > self.d_kerb - 0.4:
                self.hold = self.ctx.ticks(hold_in)
        steer = 0.0
        for t0, dur, st in self.jerks:
            if t0 <= t < t0 + dur:
                steer = st
                break
        # surging / sagging 0.6-1.0 x cruise (the stumble then averages ~20 % faster than the phase-2 stumble)
        kmh = self.kmh * 0.85 * max(0.7, self.speed_f[min(int(t), len(self.speed_f) - 1)])
        return line, steer, kmh

    def meta(self):
        return {'bike_model': self.bike_id, 'stumble_route': 'street' if self.street else 'kerb'}

    def cctv_focus(self):
        # the bike stumbles from its start down past the near-fall / lurch spot, on the far side of the road
        a_key = self.swerve_a + 10.0 if self.street else self.fall_a
        return a_key - 6.0, self.start_a, self.d_kerb - 3.0, self.d_kerb + 0.5

    def key(self):
        a_key = self.swerve_a + 10.0 if self.street else self.fall_a
        v = 0.85 * self.kmh / 3.6                  # the stumbling speed averages ~0.85 x the cruise speed
        return self.lead + (self.start_a - a_key) / v, a_key


if __name__ == '__main__':
    kit.run(CyclistHazard)
