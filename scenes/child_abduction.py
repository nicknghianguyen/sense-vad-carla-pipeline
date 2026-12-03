"""child_abduction (was person_being_carried, then kid_occlusion, until 2026-10-21): an adult walks up to a guardian and child, picks the child up and runs off carrying
them; the guardian chases.

Ported from the phase-1 notebook child-abduction-scene.ipynb (carried child: physics off + teleported 0.7 m ahead and 0.3 m up
along the abductor's yaw, then an abrupt turn into a side direction). Optimised: tick-based (the notebook
mixed time.sleep with an unsynchronised teleport loop), the grab triggers on distance, skins by 'age', the
abductor turns across the street instead of a hard-coded world vector, and there is a nominal twin.

Anomaly : guardian + child walk toward the ego; an adult walks toward them, grabs the child (carried in front),
          turns and runs away along the sidewalk (no street crossing since 2026-10-20); the guardian follows at a run.
Nominal : the same adult walks past the guardian and child; nobody is carried.
Label   : anomaly from the grab to the end of the clip.
"""
import carla

import kit
import scene_utils as su


class PersonCarried(kit.Scene):
    NAME = CATEGORY = 'child_abduction'
    SEED_NAME = 'person_being_carried'   # old name keeps the per-seed draws (kit.run), so re-renders match the dataset
    WEATHERS = ['ClearNoon', 'WetNoon', 'CloudySunset', 'ClearSunset', 'SoftRainSunset']
    AFTER, HOLD = 28.0, 24.0
    DESCRIPTION = {'anomaly': 'an adult grabs a child walking with a guardian and runs away carrying the child; '
                              'the guardian chases',
                   'nominal': 'a guardian and a child walk along the sidewalk; another adult walks past them'}

    def randomize(self):
        r = self.rng
        self.fam_a = r.uniform(10.0, 13.0)
        self.abd_a = self.fam_a - r.uniform(9.0, 12.0)       # comes from the ego side, walking +axis
        self.d = r.uniform(-1.9, -1.3)
        self.v = r.uniform(1.0, 1.2)
        self.v_abd = r.uniform(1.3, 1.5)
        self.v_run = r.uniform(3.8, 4.6)
        self.v_chase = r.uniform(3.2, 3.9)
        self.turn_after = r.uniform(1.8, 2.8)               # s of running before crossing the street
        self.react = r.uniform(0.6, 1.2)
        self.lead = r.uniform(0.5, 1.5)
        self.guardian_bp, self.abd_bp = kit.pick_walkers(self.ctx, 'adult', 2)
        self.child_bp = kit.pick_walkers(self.ctx, 'child', 1)[0]

    def setup(self):
        s = self.site
        to_ego = kit.yaw_of(s.axis) + 180.0
        self.guardian = kit.spawn_walker(self.ctx, self.guardian_bp, s.at(self.fam_a, self.d - 0.7), to_ego)
        self.child = kit.spawn_walker(self.ctx, self.child_bp, s.at(self.fam_a, self.d), to_ego)
        self.abd = kit.spawn_walker(self.ctx, self.abd_bp, s.at(self.abd_a, self.d + 0.1), kit.yaw_of(s.axis))
        self.tracked = [('guardian', self.guardian), ('child', self.child), ('abductor', self.abd)]
        self.phase, self.k, self.carry = 'wait', 0, None
        self.fwd = carla.Vector3D(-s.axis.x, -s.axis.y, 0.0)
        # phase 2c: until the trigger the family strolls together and the abductor loiters (own RNG streams)
        sd = self.ctx.args.seed * 7919 + 17
        self.idlers = [kit.Idler(self.ctx, self.child, self.fam_a, self.d, sd,
                                 followers=[(self.guardian, 0.0, self.d - 0.7)]),
                       kit.Idler(self.ctx, self.abd, self.abd_a, self.d + 0.1, sd + 1, span=(1.0, 2.0))]

    def update(self, i, t):
        s, fwd = self.site, self.fwd
        if self.carry is not None:
            self.carry.update()
        if self.phase == 'wait':
            for idl in self.idlers:
                idl.update(self.kerb, i)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase, self.k = 'walk', 0
            return self.phase
        self.k += 1
        gl, cl, al = self.guardian.get_location(), self.child.get_location(), self.abd.get_location()
        if self.phase == 'walk':
            self.go(self.guardian, -1, self.d - 0.7, self.v)
            self.go(self.child, -1, self.d, self.v)
            if self.anomaly:
                kit.walk(self.abd, su.unit2d(al, cl), self.v_abd)
                if su.dist2d(al, cl) < 0.9:
                    self.carry = kit.Carry(self.child, self.abd)
                    self.phase, self.k = 'grab', 0
                    self.mark_start(i)
            else:                                     # pass on the inside of the sidewalk
                self.go(self.abd, 1, self.d - 1.6, self.v_abd)
        elif self.phase == 'grab':                    # turn around and run off along the sidewalk with the child
            # (2026-10-20: it used to cut across the street after turn_after s; everyone stays on the sidewalk -
            # after turn_after the abductor swerves to the building side of the sidewalk instead)
            line = self.d if self.k < self.ctx.ticks(self.turn_after) else -(self.site.walk_w - 0.3)
            d_abd = s.follow(al, -1, line)
            if kit.road_ahead(self.abd, d_abd):      # block end: wait at the corner, before the kerb
                kit.stand(self.abd, face=d_abd)
            else:
                kit.walk(self.abd, d_abd, self.v_run)
            if self.k < self.ctx.ticks(self.react):
                kit.stand(self.guardian, face=su.unit2d(gl, al))
            elif su.dist2d(gl, al) < 1.5:            # caught up: confront instead of running into them
                kit.stand(self.guardian, face=su.unit2d(gl, al))
            else:
                d = su.unit2d(gl, al)
                kit.walk(self.guardian, d, self.v_chase)
                self.kerb.update(self.guardian, d, i)
        return self.phase

    CCTV_FROM = 'hi'        # the runner heads toward the ego: film from beyond, looking back

    def cctv_focus(self):
        # the grab, and the abductor's first seconds running toward the ego with the child
        _, ka = self.key()
        return ka - 20.0, ka + 4.0, -2.5, 0.3

    def key(self):
        t_meet = (self.fam_a - self.abd_a) / (self.v + self.v_abd)
        return self.lead + t_meet, self.fam_a - self.v * t_meet


if __name__ == '__main__':
    kit.run(PersonCarried)
