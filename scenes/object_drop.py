"""object_drop: a pedestrian carrying a pile of 3 boxes that blocks their view loses the pile; the boxes tumble
off the kerb into the road and are left there.

Ported from the phase-1 notebook People and Bag/ped-boxes-scenario-1.ipynb (walker + two stacked boxes moved by
set_transform, then lowered). Optimised: the boxes are held with both hands in front of the chest in the
walker's frame (the notebook moved them along world +Y only) and stacked by their real heights, the drop is a
staggered tumble (top box first) with an accelerating fall that lands each box flat, and the nominal twin carries
the same pile through. Phase 2 (docs/LESSONS.md): 3 boxes (the pile rises above the head), the walker uses the
road-side edge of the sidewalk, and the boxes fall into the gutter of the road.

Anomaly : walker with 3 stacked boxes walks along the kerb edge; the pile topples and the boxes fall into the
          road next to the kerb; the walker stops briefly, looks, and walks on leaving them.
Nominal : same walk and same brief stop; the pile stays carried.
Label   : anomaly from the slip to the end of the clip.
"""
import carla

import kit

BOXES = ['static.prop.box01', 'static.prop.box02', 'static.prop.box03']     # ~0.65 m moving boxes
N_BOXES = 3


class ObjectDrop(kit.Scene):
    NAME = CATEGORY = 'object_drop'
    WEATHERS = ['ClearSunset', 'CloudyNoon', 'HardRainNoon', 'ClearNoon', 'WetSunset']
    AFTER, HOLD = 28.0, 24.0
    DESCRIPTION = {'anomaly': 'a pedestrian carrying a pile of boxes drops them off the kerb into the road and '
                              'leaves them there',
                   'nominal': 'a pedestrian carries a pile of boxes along the sidewalk'}

    def randomize(self):
        r = self.rng
        self.box_ids = [r.choice(BOXES) for _ in range(N_BOXES)]
        self.box_yaw = [r.uniform(-6.0, 6.0) for _ in range(N_BOXES)]     # a hand-stacked pile is not aligned
        self.v = r.uniform(0.9, 1.2)                # carrying: slower walk
        self.start_a = r.uniform(10.0, 13.0)
        self.d = r.uniform(-1.0, -0.7)              # road-side edge of the sidewalk (kerb at 0)
        self.drop_after = r.uniform(4.0, 6.5)       # s of walking before the slip
        self.stop_s = r.uniform(1.0, 2.0)
        # where each box lands: (along offset, gap between kerb and box, tumble, spin); bottom box first.
        # Gap <= 0.25 m keeps the boxes in the gutter, clear of the ego's wheels.
        # Boxes are ~0.65 m and have no collisions, so they land >= 0.75 m apart along the road (no overlap).
        self.spread = [(r.uniform(-0.3, 0.0), r.uniform(0.05, 0.20), r.uniform(70, 110), r.uniform(-25, 25)),
                       (r.uniform(0.75, 0.95), r.uniform(0.05, 0.25), r.uniform(-200, -70), r.uniform(-35, 35)),
                       (r.uniform(1.75, 2.1), r.uniform(0.05, 0.25), r.uniform(80, 200), r.uniform(-40, 40))]
        self.delay = [r.uniform(0.18, 0.26), r.uniform(0.08, 0.14), 0.0]   # top box goes first
        self.lead = r.uniform(0.5, 1.5)
        self.walker_bp = kit.pick_walkers(self.ctx, 'adult', 1)[0]

    def setup(self):
        s = self.site
        yaw = kit.yaw_of(s.axis) + 180.0
        self.w = kit.spawn_walker(self.ctx, self.walker_bp, s.at(self.start_a, self.d), yaw)
        self.boxes = [kit.spawn_prop(self.ctx, b, s.at(self.start_a, self.d, 3.0 + k)) for k, b in enumerate(self.box_ids)]
        # held in front of the chest with both hands, each box standing on the one below
        self.holds, lift = [], 0.0
        for b, y in zip(self.boxes, self.box_yaw):
            self.holds.append(kit.PropOnHand(b, self.w, grip='front', lift=lift, yaw=y, dt=self.ctx.args.sim_dt))
            lift += 2.0 * b.bounding_box.extent.z
        self.tracked = [('walker', self.w)] + [(f'box{k}', b) for k, b in enumerate(self.boxes)]
        self.phase, self.k = 'wait', 0
        self.lowers = [None] * N_BOXES
        self.drop_k = None
        self.idler = kit.Idler(self.ctx, self.w, self.start_a, self.d, self.ctx.args.seed * 7919 + 17)   # phase 2c: stroll until the trigger

    def hazards(self):
        return [self.w]          # the boxes lie in the gutter, clear of the ego's path: it creeps past them

    def update(self, i, t):
        s = self.site
        for k, (h, lw) in enumerate(zip(self.holds, self.lowers)):
            if lw is None:
                if self.drop_k is not None and i - self.drop_k >= self.ctx.ticks(self.delay[k]):
                    a0 = s.along(self.boxes[k].get_location())
                    da, dd, tumble, spin = self.spread[k]
                    dest = s.at(a0 - da, dd + self.boxes[k].bounding_box.extent.y)
                    fall = 0.38 + 0.12 * k                     # higher boxes fall longer
                    self.lowers[k] = kit.Lower(self.boxes[k], dest, self.ctx.ticks(fall), tumble_deg=tumble,
                                               ground_z=kit.ground_z_at(self.ctx, dest, s.ground_z), yaw_deg=spin)
                else:
                    h.update()
            else:
                lw.update()
        if self.phase == 'wait':
            self.idler.update(self.kerb, i)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase, self.k = 'walk', 0
        elif self.phase == 'walk':
            self.go(self.w, -1, self.d, self.v)
            self.kerb.update(self.w, self.site.follow(self.w.get_location(), -1, self.d), i)
            self.k += 1
            if self.k >= self.ctx.ticks(self.drop_after):
                self.phase, self.k = 'stop', 0
                if self.anomaly:
                    self.drop_k = i
                    self.mark_start(i)
        elif self.phase == 'stop':
            kit.stand(self.w)
            self.k += 1
            if self.k >= self.ctx.ticks(self.stop_s):
                self.phase = 'leave'
        elif self.phase == 'leave':
            self.go(self.w, -1, self.d, self.v * (1.2 if self.anomaly else 1.0))
        return self.phase

    def key(self):
        return self.lead + self.drop_after, self.start_a - self.v * self.drop_after


if __name__ == '__main__':
    kit.run(ObjectDrop)
