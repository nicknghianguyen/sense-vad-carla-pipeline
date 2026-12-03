"""bag_theft: a thief runs up behind a pedestrian, snatches the bag and sprints off; the victim chases.

Ported from the phase-1 notebook People and Bag/ped-bag-scenario-3.ipynb and ped-bag-scenario-stealing_town1.ipynb.
Optimised: one deterministic tick-based state machine instead of three overlapping sleep loops (the original
re-applied the chase control every iteration and slept 0.5 s per tick after the snatch); the bag is held in the
walkers' hands (body-frame hand, docs/LESSONS.md); the snatch triggers at < 0.9 m (as in the notebook).

Anomaly : victim walks with a bag; the thief, walking behind, breaks into a sprint, grabs the bag, runs past the
          ego; the victim freezes ~0.7 s, then chases.
Nominal : same two walkers; the second one simply overtakes at a brisk walk, no contact.
Label   : anomaly from the thief's sprint start to the end of the clip.
"""
import carla

import kit
import scene_utils as su

BAGS = ['static.prop.briefcase', 'static.prop.shoppingbag']    # hand-held only (a trolley case is not snatched)


class BagTheft(kit.Scene):
    NAME = CATEGORY = 'bag_theft'
    WEATHERS = ['CloudyNoon', 'ClearSunset', 'WetCloudyNoon', 'ClearNoon', 'SoftRainNoon']
    AFTER, HOLD = 26.0, 22.0
    DESCRIPTION = {'anomaly': 'a running thief snatches a bag from a pedestrian and flees; the victim chases',
                   'nominal': 'two pedestrians walk the same way on the sidewalk; one overtakes the other'}

    def randomize(self):
        r = self.rng
        self.bag_id = r.choice(BAGS)
        self.v_victim = r.uniform(1.0, 1.3)
        self.v_walk = r.uniform(1.4, 1.6)
        self.v_run = r.uniform(4.0, 5.0)
        self.v_chase = r.uniform(3.6, 4.4)
        self.victim_a = r.uniform(12.0, 15.0)
        self.thief_gap = r.uniform(7.0, 9.0)
        self.d = r.uniform(-2.0, -1.2)
        self.sprint_at = r.uniform(3.0, 4.5)        # s after trigger
        self.shock = r.uniform(0.5, 1.0)
        self.lead = r.uniform(0.5, 1.5)
        self.victim_bp, self.thief_bp = kit.pick_walkers(self.ctx, 'adult', 2)

    def setup(self):
        s = self.site
        yaw = kit.yaw_of(s.axis) + 180.0          # both walk toward the ego (-axis)
        self.victim = kit.spawn_walker(self.ctx, self.victim_bp, s.at(self.victim_a, self.d), yaw)
        self.thief = kit.spawn_walker(self.ctx, self.thief_bp, s.at(self.victim_a + self.thief_gap, self.d), yaw)
        self.bag = kit.spawn_prop(self.ctx, self.bag_id, s.at(self.victim_a, self.d, 1.0))
        self.hold = kit.PropOnHand(self.bag, self.victim, 'crl_hand__R', dt=self.ctx.args.sim_dt)
        self.tracked = [('victim', self.victim), ('thief', self.thief), ('bag', self.bag)]
        self.phase, self.k, self.cornered = 'wait', 0, False
        self.fwd = carla.Vector3D(-s.axis.x, -s.axis.y, 0.0)
        # phase 2c: stroll until the trigger (the thief tails the victim at the same gap; own RNG stream)
        self.idler = kit.Idler(self.ctx, self.victim, self.victim_a, self.d, self.ctx.args.seed * 7919 + 17,
                               followers=[(self.thief, self.thief_gap, self.d)])

    def update(self, i, t):
        s, fwd = self.site, self.fwd
        self.hold.update()
        if self.phase == 'wait':
            self.idler.update(self.kerb, i)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase = 'walk'
        elif self.phase == 'walk':
            self.go(self.victim, -1, self.d, self.v_victim)
            self.go(self.thief, -1, self.d, self.v_walk)
            if t >= self.ctx.ticks(self.sprint_at):
                self.phase = 'approach'
                self.mark_start(i)
        elif self.phase == 'approach':
            self.go(self.victim, -1, self.d, self.v_victim)
            vl, tl = self.victim.get_location(), self.thief.get_location()
            if self.anomaly:
                aim = carla.Location(vl.x - s.to_road.x * 0.35, vl.y - s.to_road.y * 0.35, vl.z)
                kit.walk(self.thief, su.unit2d(tl, aim), self.v_run)
                if su.dist2d(vl, tl) < 0.9:                       # snatch
                    self.hold = kit.PropOnHand(self.bag, self.thief, 'crl_hand__L', dt=self.ctx.args.sim_dt)
                    self.phase, self.k = 'flee', 0
            else:                                                 # overtake on the inside of the sidewalk
                self.go(self.thief, -1, self.d - 0.9, self.v_walk)
                if s.along(tl) < s.along(vl) - 3.0:
                    self.phase = 'apart'
        elif self.phase == 'flee':
            self.k += 1
            vl, tl = self.victim.get_location(), self.thief.get_location()
            # phase 2c: at a block end the thief is cornered and stops (the victim used to keep running into them)
            d_th = s.follow(tl, -1, self.d)
            if not self.cornered and kit.road_ahead(self.thief, d_th):
                self.cornered = True
            if self.cornered:
                kit.stand(self.thief, face=su.unit2d(tl, vl))
            else:
                self.go(self.thief, -1, self.d, self.v_run)
            if self.k < self.ctx.ticks(self.shock):
                kit.stand(self.victim, face=fwd)
            elif su.dist2d(vl, tl) < 1.3:              # caught up: confront instead of running into the thief
                kit.stand(self.victim, face=su.unit2d(vl, tl))
            else:
                kit.walk(self.victim, su.unit2d(vl, tl), self.v_chase)
        elif self.phase == 'apart':
            self.go(self.victim, -1, self.d, self.v_victim)
            self.go(self.thief, -1, self.d - 0.9, self.v_walk)
        return self.phase

    CCTV_FROM = 'hi'        # the runner heads toward the ego: film from beyond, looking back

    def cctv_focus(self):
        # the snatch, and the thief's first seconds fleeing toward the ego (the victim chasing)
        _, ka = self.key()
        return ka - 20.0, ka + 4.0, -2.0, 0.3

    def key(self):
        # snatch: the thief closes the gap at (v_run - v_victim) after the sprint starts
        gap = self.thief_gap - (self.v_walk - self.v_victim) * self.sprint_at
        t = self.lead + self.sprint_at + max(0.0, gap) / (self.v_run - self.v_victim)
        return t, self.victim_a - self.v_victim * (t - self.lead)


if __name__ == '__main__':
    kit.run(BagTheft)
