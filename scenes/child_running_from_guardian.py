"""child_running_from_guardian: a child walking with a parent suddenly bolts away along the sidewalk
(the into-the-street variant was removed on 2026-10-20); the parent runs after the child.

Ported from the phase-1 notebook single-ped/child-parent.ipynb, child-parent_town1.ipynb (sudden 4 m/s sprint + turn) and
child_parent_nominal_town1.ipynb (nominal). Optimised: walker skins by the 'age' attribute (not list
indices 4/20), a tick-based timeline, kerb step-up for street escapes, the parent actually pursues the child's
position, and the nominal twin is the identical walk.

Anomaly : parent + child walk side by side; the child sprints away back along the sidewalk; the parent reacts after ~0.6 s and chases; the child
          slows after ~10 m and the parent catches up.
Nominal : the same parent + child walk together past the ego.
Label   : anomaly from the bolt to the moment the parent reaches the child (+1 s), else to the end.
"""
import carla

import kit
import scene_utils as su


class ChildRunning(kit.Scene):
    NAME = CATEGORY = 'child_running_from_guardian'
    WEATHERS = ['ClearNoon', 'CloudySunset', 'SoftRainNoon', 'WetCloudyNoon', 'ClearSunset']
    AFTER, HOLD = 26.0, 22.0
    DESCRIPTION = {'anomaly': 'a child walking with a parent suddenly runs away; the parent chases after the child',
                   'nominal': 'a parent and a child walk together along the sidewalk'}

    def randomize(self):
        r = self.rng
        self.start_a = r.uniform(11.0, 14.0)
        self.d = r.uniform(-2.0, -1.4)
        self.v = r.uniform(1.0, 1.25)
        self.bolt_after = r.uniform(3.0, 5.0)
        r.random()                                   # (was: into_street; kept so the other per-seed draws hold)
        self.into_street = False                     # 2026-10-20: pedestrians stay on the sidewalk
        self.v_child = r.uniform(3.8, 4.6)          # the child gets away first; caught after it stops
        self.v_parent = r.uniform(3.0, 3.6)
        self.react = r.uniform(0.4, 0.9)
        self.run_len = r.uniform(8.0, 12.0)
        self.street_d = r.uniform(1.5, 3.0)
        self.lead = r.uniform(0.5, 1.5)
        self.parent_bp = kit.pick_walkers(self.ctx, 'adult', 1)[0]
        self.child_bp = kit.pick_walkers(self.ctx, 'child', 1)[0]

    def setup(self):
        s = self.site
        # 2026-10-21: keep both inside the clear walkway (Town05 left: 1.3 m before the wall; the parent's
        # d - 0.6 = -2.0..-2.6 m put it behind the wall for the whole clip - train anomaly_004)
        self.dp = max(self.d - 0.6, -(s.walk_w - 0.25))     # parent: building side
        self.dc = min(self.d, self.dp + 0.6)                 # child: kerb side
        yaw = kit.yaw_of(s.axis) + 180.0
        self.parent = kit.spawn_walker(self.ctx, self.parent_bp, s.at(self.start_a, self.dp), yaw)
        self.child = kit.spawn_walker(self.ctx, self.child_bp, s.at(self.start_a, self.dc), yaw)
        self.tracked = [('parent', self.parent), ('child', self.child)]
        self.phase, self.k = 'wait', 0
        self.fwd = carla.Vector3D(-s.axis.x, -s.axis.y, 0.0)
        # phase 2c: stroll together until the trigger instead of standing frozen (own RNG stream)
        self.idler = kit.Idler(self.ctx, self.child, self.start_a, self.dc, self.ctx.args.seed * 7919 + 17,
                               followers=[(self.parent, 0.0, self.dp)])

    def update(self, i, t):
        s, fwd = self.site, self.fwd
        if self.phase == 'wait':
            self.idler.update(self.kerb, i)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase, self.k = 'walk', 0
            return self.phase
        self.k += 1
        if self.phase == 'walk':
            self.go(self.parent, -1, self.dp, self.v)
            self.go(self.child, -1, self.dc, self.v)
            if self.anomaly and self.k >= self.ctx.ticks(self.bolt_after):
                cl = self.child.get_location()
                a0 = s.along(cl)
                if self.into_street:
                    self.goal = s.at(a0 - self.run_len * 0.8, self.street_d)
                else:
                    self.goal = s.at(a0 + self.run_len, self.dc)
                self.phase, self.k = 'bolt', 0
                self.mark_start(i)
        elif self.phase == 'bolt':
            cl, pl = self.child.get_location(), self.parent.get_location()
            d_child = su.unit2d(cl, self.goal)
            arrived = su.dist2d(cl, self.goal) < 0.8
            kit.walk(self.child, d_child, 0.0 if arrived else self.v_child)
            self.kerb.update(self.child, d_child, i)
            if self.k < self.ctx.ticks(self.react):
                kit.stand(self.parent, face=d_child)
            else:
                d_par = su.unit2d(pl, cl)
                kit.walk(self.parent, d_par, self.v_parent)
                self.kerb.update(self.parent, d_par, i)
            if su.dist2d(cl, pl) < 0.9 and self.k > self.ctx.ticks(self.react + 0.5):
                self.phase, self.k = 'caught', 0
        elif self.phase == 'caught':
            kit.stand(self.child)
            kit.stand(self.parent, face=su.unit2d(self.parent.get_location(), self.child.get_location()))
            if self.k == self.ctx.ticks(1.0):
                self.mark_end(i)
            if self.k >= self.ctx.ticks(1.5):              # phase 2: lead the child back off the street
                self.phase, self.k = 'return', 0
        elif self.phase == 'return':
            # back to the sidewalk line, then walk on together (they used to stand in the lane until the clip
            # ended, so the ego was blocked for ~20 s)
            for w, d in ((self.parent, self.dp), (self.child, self.dc)):
                wl = w.get_location()
                if s.kerb_dist(wl) > d + 0.4:
                    dirn = su.unit2d(wl, s.at(s.along(wl) - 1.0, d))
                    kit.walk(w, dirn, self.v)
                    self.kerb.update(w, dirn, i)
                else:
                    self.go(w, -1, d, self.v)
        return self.phase

    def cctv_focus(self):
        # the bolt runs away from the ego (+axis) for run_len m; the parent chases
        _, ka = self.key()
        return ka - 3.0, ka + self.run_len + 4.0, -2.0, 0.3

    def key(self):
        return self.lead + self.bolt_after, self.start_a - self.v * self.bolt_after


if __name__ == '__main__':
    kit.run(ChildRunning)
