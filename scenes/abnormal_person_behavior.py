"""abnormal_person_behavior: a pedestrian staggers (drunk / unwell), collapses and lies on the sidewalk;
bystanders come over and stand around them.

Ported from the phase-1 notebook single-ped/ped.ipynb (drunk sway loop + collapse) and ped-scenario/ped_lying_floor.ipynb
(person on the floor among bystanders). Optimised: the collapse used carla.WalkerBoneControl, which does not
exist in CARLA 0.9.16 - replaced by kit.Fall (scripted fall to lying); the sway is tick-based; bystanders and
the nominal twin share the same walkers and paths.

Anomaly : walker sways left/right with stop-and-go speed, stumbles and collapses; 2-3 bystanders gather.
Nominal : same walker walks straight at a normal pace; the bystanders walk their normal routes.
Label   : anomaly from the first stagger to the end of the clip.
"""
import math

import carla

import kit
import scene_utils as su


class AbnormalPerson(kit.Scene):
    NAME = CATEGORY = 'abnormal_person_behavior'
    WEATHERS = ['CloudyNoon', 'WetSunset', 'ClearNoon', 'MidRainyNoon', 'CloudySunset']
    AFTER, HOLD = 30.0, 27.0
    DESCRIPTION = {'anomaly': 'a pedestrian staggers erratically, collapses on the sidewalk; bystanders gather',
                   'nominal': 'a pedestrian walks normally along the sidewalk; other pedestrians pass by'}

    def randomize(self):
        r = self.rng
        self.start_a = r.uniform(11.0, 14.0)
        self.d = r.uniform(-1.8, -1.0)
        self.v_norm = r.uniform(1.1, 1.3)
        self.v_drunk = r.uniform(0.45, 0.7)
        self.sway = r.uniform(0.35, 0.6)
        self.collapse_after = r.uniform(7.0, 9.5)   # s of staggering
        self.backward = r.random() < 0.4
        self.n_by = r.randint(2, 3)
        self.by_start = [(r.uniform(-8.0, -3.0), r.uniform(-2.4, -1.0)) for _ in range(self.n_by)]
        self.by_delay = [r.uniform(0.8, 2.0) for _ in range(self.n_by)]
        self.by_v = [r.uniform(1.1, 1.5) for _ in range(self.n_by)]
        self.lead = r.uniform(0.5, 1.5)
        self.bps = kit.pick_walkers(self.ctx, 'adult', 1 + self.n_by)
        self.sway_seq = [r.uniform(-1, 1) for _ in range(400)]     # pre-drawn so both variants stay in sync

    def setup(self):
        s = self.site
        yaw = kit.yaw_of(s.axis) + 180.0
        self.w = kit.spawn_walker(self.ctx, self.bps[0], s.at(self.start_a, self.d), yaw)
        self.by = [kit.spawn_walker(self.ctx, bp, s.at(a, d), kit.yaw_of(s.axis))
                   for bp, (a, d) in zip(self.bps[1:], self.by_start)]
        self.tracked = [('person', self.w)] + [(f'bystander{k}', b) for k, b in enumerate(self.by)]
        self.phase, self.k, self.fall, self.fallen_at = 'wait', 0, None, None
        self.fwd = carla.Vector3D(-s.axis.x, -s.axis.y, 0.0)
        sd = self.ctx.args.seed * 7919 + 17                                    # phase 2c: stroll until the trigger
        self.idlers = [kit.Idler(self.ctx, self.w, self.start_a, self.d, sd)] + \
                      [kit.Idler(self.ctx, b, a, d, sd + 1 + k, span=(1.0, 2.5))
                       for k, (b, (a, d)) in enumerate(zip(self.by, self.by_start))]

    def update(self, i, t):
        s = self.site
        if self.phase == 'wait':
            for idl in self.idlers:
                idl.update(self.kerb, i)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase, self.k = 'walk', 0
                self.mark_start(i)
            return self.phase
        self.k += 1
        if self.phase == 'walk':
            if self.anomaly:
                idx = self.k // self.ctx.ticks(0.25)                       # new sway target 4x per second
                lat = self.sway * self.sway_seq[idx % len(self.sway_seq)]
                stop_go = 0.5 + 0.5 * math.sin(self.k / self.ctx.ticks(1.3))
                wl = self.w.get_location()
                f, tr = s.follow(wl, -1, self.d), s.to_road_at(wl)          # local frame (curved roads)
                d = carla.Vector3D(f.x + tr.x * lat, f.y + tr.y * lat, 0.0)
                n = math.hypot(d.x, d.y)
                # keep the drunk on the sidewalk side of the kerb
                if s.kerb_dist(wl) > -0.4 and lat > 0:
                    d = carla.Vector3D(f.x - tr.x * 0.4, f.y - tr.y * 0.4, 0.0)
                    n = math.hypot(d.x, d.y)
                kit.walk(self.w, carla.Vector3D(d.x / n, d.y / n, 0.0), self.v_drunk * (0.3 + 0.7 * stop_go))
                if self.k >= self.ctx.ticks(self.collapse_after):
                    tf = self.w.get_transform()
                    self.fall = kit.Fall(self.ctx, self.w, tf.get_forward_vector() if not self.backward
                                         else carla.Vector3D(-tf.get_forward_vector().x, -tf.get_forward_vector().y, 0),
                                         backward=self.backward)
                    self.phase, self.fallen_at = 'down', self.k
            else:
                self.go(self.w, -1, self.d, self.v_norm)
        elif self.phase == 'down':
            self.fall.update()
        # bystanders: walk +axis (toward the person); in the anomaly they stop around the fallen person
        for k, b in enumerate(self.by):
            if self.k < self.ctx.ticks(self.by_delay[k]):
                self.idlers[1 + k].update(self.kerb, i)
                continue
            if self.anomaly and self.fallen_at is not None and self.k > self.fallen_at + self.ctx.ticks(0.8 + 0.5 * k):
                p = self.w.get_location()
                spot = kit.ring(carla.Location(p.x, p.y, p.z), self.n_by, 1.1, phase=0.6)[k][0]
                if kit.walk_to(b, spot, self.by_v[k] * 1.3, tol=0.35):
                    kit.stand(b, face=su.unit2d(b.get_location(), p))
            else:
                self.go(b, 1, self.by_start[k][1], self.by_v[k])
        return self.phase

    def key(self):
        return self.lead + self.collapse_after, self.start_a - self.v_drunk * 0.65 * self.collapse_after


if __name__ == '__main__':
    kit.run(AbnormalPerson)
