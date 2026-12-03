"""unattended_bag: a pedestrian sets a bag down on the sidewalk and walks away without it.

Ported from the phase-1 notebook People and Bag/ped-bag-scenario.ipynb (bag left in the road), ped-bag-scenario-2.ipynb
(bag left on the sidewalk) and nominal_bag/scenario_ped_with_bag.ipynb (nominal walk with a bag).
Optimised: the bag is held in the walker's hand in its frame (not world-axis offsets; the trolley case is rolled), timing is in
ticks (sync mode) instead of time.sleep loops, and the nominal twin has the identical walk and pause.

Anomaly : walker carrying a bag stops, puts it down at its feet (or on the kerb edge), walks away out of view.
Nominal : same walk, same pause (e.g. checking a phone), then continues carrying the bag.
Label   : anomaly from the moment the bag is released to the end of the clip.

Run: python3 unattended_bag.py --seed 0 --variant anomaly [--view both] [--no-display]
"""
import carla

import kit
import scene_utils as su

BAGS = ['static.prop.briefcase', 'static.prop.travelcase', 'static.prop.shoppingbag', 'static.prop.guitarcase']


class UnattendedBag(kit.Scene):
    NAME = CATEGORY = 'unattended_bag'
    WEATHERS = ['ClearNoon', 'CloudySunset', 'WetNoon', 'SoftRainSunset', 'FoggyNoon']
    AFTER, HOLD = 30.0, 26.0
    DESCRIPTION = {'anomaly': 'a pedestrian puts a bag down on the sidewalk and walks away leaving it unattended',
                   'nominal': 'a pedestrian carrying a bag pauses on the sidewalk, then walks on with the bag'}

    @staticmethod
    def add_args(ap):
        ap.add_argument('--drop-earlier', type=float, default=2.0,
                        help='seconds of walking earlier than the drawn drop point (2026-10-21 default 2; 0 = as rendered '
                             'before goal 22)')

    def randomize(self):
        r = self.rng
        self.bag_id = r.choice(BAGS)
        self.v = r.uniform(1.1, 1.4)
        self.start_a = r.uniform(10.0, 14.0)
        self.drop_a = r.uniform(-1.0, 2.5)
        self.lane_d = r.uniform(-2.2, -1.2)         # walking line on the sidewalk
        self.drop_d = r.choice([-0.4, self.lane_d + 0.5])   # kerb edge or at the feet
        self.pause = r.uniform(1.2, 2.5)
        self.leave_dir = r.choice([-1.0, 1.0])     # walk on (toward the ego) or turn back
        self.lead = r.uniform(1.0, 2.5)
        self.walker_bp = kit.pick_walkers(self.ctx, 'adult', 1)[0]
        # 2026-10-21: put the bag down 2 s of walking earlier (anomaly_003: dropped behind a street light, 17 m in
        # front of the ego); after all draws, so the per-seed draws are unchanged
        self.drop_a += self.ctx.args.drop_earlier * self.v

    def setup(self):
        s = self.site
        self.w = kit.spawn_walker(self.ctx, self.walker_bp, s.at(self.start_a, self.lane_d), kit.yaw_of(s.axis) + 180)
        self.bag = kit.spawn_prop(self.ctx, self.bag_id, s.at(self.start_a, self.lane_d, 1.0))
        self.hold = kit.PropOnHand(self.bag, self.w, 'crl_hand__R', dt=self.ctx.args.sim_dt)   # travelcase: rolled
        self.tracked = [('walker', self.w), ('bag', self.bag)]
        self.phase, self.k, self.lower = 'wait', 0, None
        self.drop_pt = s.at(self.drop_a, self.lane_d)
        self.idler = kit.Idler(self.ctx, self.w, self.start_a, self.lane_d, self.ctx.args.seed * 7919 + 17)   # phase 2c: stroll until the trigger

    def update(self, i, t):
        s, back = self.site, carla.Vector3D(-self.site.axis.x, -self.site.axis.y, 0.0)
        if self.lower is None:             # in the hand until (anomaly only) it is put down
            self.hold.update()
        if self.phase == 'wait':
            self.idler.update(self.kerb, i)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase = 'walk'
        elif self.phase == 'walk':
            if kit.walk_to(self.w, self.drop_pt, self.v, tol=0.4):
                self.phase, self.k = 'pause', 0
        elif self.phase == 'pause':
            kit.stand(self.w)
            self.k += 1
            if self.anomaly and self.k == self.ctx.ticks(0.5):        # bend down: bag goes to the ground
                dest = s.at(self.drop_a + 0.3 * self.leave_dir * -1, self.drop_d)
                self.lower = kit.Lower(self.bag, dest, self.ctx.ticks(0.5),
                                       ground_z=kit.ground_z_at(self.ctx, dest, s.ground_z))
                self.mark_start(i)
            if self.lower is not None:
                self.lower.update()
            if self.k >= self.ctx.ticks(self.pause):
                self.phase = 'leave'
        elif self.phase == 'leave':
            self.go(self.w, self.leave_dir, self.lane_d, self.v)
            if self.lower is not None:
                self.lower.update()
        return f'{self.phase}'

    def key(self):
        t_walk = (self.start_a - self.drop_a) / self.v
        return self.lead + t_walk + 0.5, self.drop_a


if __name__ == '__main__':
    kit.run(UnattendedBag)
