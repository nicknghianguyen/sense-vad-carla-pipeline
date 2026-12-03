"""person_being_carried (2026-10-29): two people lift a third person and carry them, lying horizontally between them,
along the sidewalk. Made for the test set only (an open-set anomaly type unseen in training).

Not the old person_being_carried (that scene is child_abduction.py, one adult carrying a child). No collapse either
(abnormal_person_behavior has that): the carried person is walking with the carriers when they lift them.

Anomaly : three adults walk single file toward the ego and stop; the two outer people step to the middle person's
          head and feet, lift them to horizontal at waist height and carry them off along the sidewalk, one carrier
          at each end.
Nominal : the same three people walk the same route, stop for the same time to chat, then walk on at the same pace.
Label   : anomaly from the start of the lift to the end of the clip.

CARLA 0.9.16 has no WalkerBoneControl: the carried person is a stiff body (physics off, teleported every tick to
the carriers' midpoint, pitched to horizontal, like kit.Fall); the carriers' arms keep their walking animation.

Run (CARLA server on localhost:2000)
  python3 person_being_carried.py --seed 10 --variant anomaly --view both --frames none --no-display
  python3 person_being_carried.py --seed 10 --preview
"""
import math

import carla

import kit
import scene_utils as su


class TwoCarry:
    """The carried walker (physics off) held horizontally between two carriers: lift() rotates it from standing to
    lying in place, update() keeps it at the carriers' midpoint, `lift_z` above their capsule centres."""

    def __init__(self, carried, front, back, lift_ticks, lift_z=0.1):
        self.w, self.front, self.back = carried, front, back
        self.n, self.lift_z, self.k = lift_ticks, lift_z, 0
        carried.apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))
        carried.set_simulate_physics(False)
        kit._SCRIPTED.add(carried.id)
        tf = carried.get_transform()
        self.loc0, self.yaw0 = tf.location, tf.rotation.yaw

    def update(self):
        fl, bl = self.front.get_location(), self.back.get_location()
        mid = carla.Location((fl.x + bl.x) / 2, (fl.y + bl.y) / 2, (fl.z + bl.z) / 2 + self.lift_z)
        if self.k < self.n:                       # lift: rotate up in place, easing out
            p = self.k / self.n
            e = math.sin(p * math.pi / 2)
            loc = carla.Location(self.loc0.x + (mid.x - self.loc0.x) * p, self.loc0.y + (mid.y - self.loc0.y) * p,
                                 self.loc0.z + (mid.z - self.loc0.z) * p)
            rot = carla.Rotation(pitch=88.0 * e, yaw=self.yaw0)     # + pitch = tips backwards: lying face up
            self.k += 1
        else:                                     # carried: feet toward the front carrier
            loc, rot = mid, carla.Rotation(pitch=88.0, yaw=kit.yaw_of(su.unit2d(bl, fl)))
        self.w.set_transform(carla.Transform(loc, rot))


class PersonBeingCarried(kit.Scene):
    NAME = CATEGORY = 'person_being_carried'
    SEED_NAME = 'two_person_carry'   # child_abduction.py seeds with 'person_being_carried'; keep the draws independent
    WEATHERS = ['ClearNoon', 'CloudySunset', 'WetNoon', 'CloudyNoon', 'ClearSunset']
    AFTER = 24.0
    DESCRIPTION = {'anomaly': 'two people lift a third person and carry them horizontally along the sidewalk',
                   'nominal': 'three people walk along the sidewalk, stop briefly to chat and walk on'}
    GAP = 1.3          # walking spacing in the file (m)
    HOLD_GAP = 1.05    # carrier to body centre while carrying (m): head and feet end at the carriers
    FAR_EXTRA = 13.0   # far sidewalk: extra ego distance before the lift (m), see key()

    def randomize(self):
        r = self.rng
        self.start_a = r.uniform(10.0, 13.0)     # middle person (carried) at the start
        self.d = r.uniform(-1.5, -1.0)
        self.v = r.uniform(1.0, 1.3)              # walking speed
        self.walk_t = r.uniform(2.0, 3.5)         # walk after the lead, then the stop
        self.react = r.uniform(0.9, 1.4)          # stop -> lift (carriers step into place)
        self.lift_t = r.uniform(0.9, 1.3)
        self.v_carry = r.uniform(0.8, 1.05)
        self.lead = r.uniform(0.5, 1.5)
        self.carried_bp, self.front_bp, self.back_bp = kit.pick_walkers(self.ctx, 'adult', 3)

    def setup(self):
        s = self.site
        self.d = max(self.d, -(s.walk_w - 0.4))
        to_ego = kit.yaw_of(s.axis) + 180.0
        self.carried = kit.spawn_walker(self.ctx, self.carried_bp, s.at(self.start_a, self.d), to_ego)
        self.front = kit.spawn_walker(self.ctx, self.front_bp, s.at(self.start_a - self.GAP, self.d), to_ego)
        self.back = kit.spawn_walker(self.ctx, self.back_bp, s.at(self.start_a + self.GAP, self.d), to_ego)
        self.tracked = [('person_carried', self.carried), ('porter_front', self.front), ('porter_back', self.back)]
        sd = self.ctx.args.seed * 7919 + 31
        self.idler = kit.Idler(self.ctx, self.carried, self.start_a, self.d, sd, span=(1.0, 2.0),
                               followers=[(self.front, -self.GAP, self.d), (self.back, self.GAP, self.d)])
        self.phase, self.k, self.carry = 'wait', 0, None

    def _file(self, lead, others, v):
        """`lead` walks toward the ego at v; `others` = [(walker, da)] keep their along-offset from it."""
        s = self.site
        self.go(lead, -1, self.d, v)
        la = s.along(lead.get_location())
        for w, da in others:
            err = s.along(w.get_location()) - (la + da)   # > 0: behind its slot (walking toward -a)
            self.go(w, -1, self.d, max(0.0, min(1.8, v * (1.0 + 0.8 * err))))

    def update(self, i, t):
        s, ctx = self.site, self.ctx
        if self.phase == 'wait':
            self.idler.update(self.kerb, i)
            if t is not None and t >= ctx.ticks(self.lead):
                self.phase, self.k = 'walk', 0
            return self.phase
        self.k += 1
        if self.phase == 'walk':
            self._file(self.carried, [(self.front, -self.GAP), (self.back, self.GAP)], self.v)
            if self.k >= ctx.ticks(self.walk_t):
                self.phase, self.k = 'stop', 0
                self.stop_a = s.along(self.carried.get_location())
        elif self.phase == 'stop':
            cl = self.carried.get_location()
            if self.anomaly:      # carriers step to the head / feet ends and face the body
                kit.stand(self.carried, face=s.follow(cl, -1, self.d))
                for w, da in ((self.front, -self.HOLD_GAP), (self.back, self.HOLD_GAP)):
                    if kit.walk_to(w, s.at(self.stop_a + da, self.d), 0.6, tol=0.12):
                        kit.stand(w, face=su.unit2d(w.get_location(), cl))
            else:                 # chat: everyone faces the middle person, who turns to the front one
                kit.stand(self.carried, face=su.unit2d(cl, self.front.get_location()))
                for w in (self.front, self.back):
                    kit.stand(w, face=su.unit2d(w.get_location(), cl))
            if self.k >= ctx.ticks(self.react):
                self.phase, self.k = 'lift', 0
                if self.anomaly:
                    self.carry = TwoCarry(self.carried, self.front, self.back, ctx.ticks(self.lift_t))
                    self.mark_start(i)
        elif self.phase == 'lift':
            if self.anomaly:
                self.carry.update()
            if self.k >= ctx.ticks(self.lift_t):
                self.phase, self.k = 'carry', 0
        elif self.phase == 'carry':
            if self.anomaly:
                self._file(self.front, [(self.back, 2 * self.HOLD_GAP)], self.v_carry)
                self.carry.update()
            else:
                self._file(self.carried, [(self.front, -self.GAP), (self.back, self.GAP)], self.v_carry)
        return self.phase

    def lift_point(self):
        return self.lead + self.walk_t + self.react, self.start_a - self.v * self.walk_t

    def key(self):
        """The lift. On the far sidewalk the plan point moves FAR_EXTRA m toward the ego's approach, so the ego is
        ~VIEW_GAP + FAR_EXTRA m before the lift (far sidewalks are up to 20 m off-axis; at 25 m it was 40 deg)."""
        t, a = self.lift_point()
        if self.site.side == 'left':
            a += -self.FAR_EXTRA if not self.site.mirrored else self.FAR_EXTRA
        return t, a

    def cctv_focus(self):
        _, a_key = self.lift_point()
        return a_key - 10.0, self.start_a + self.GAP + 2.0, -2.2, 0.3

    def meta(self):
        return {'walk_speed_mps': round(self.v, 2), 'carry_speed_mps': round(self.v_carry, 2),
                'stop_s': round(self.react, 2), 'lift_s': round(self.lift_t, 2),
                'carrier_gap_m': 2 * self.HOLD_GAP, 'lift_a': round(self.lift_point()[1], 2)}


if __name__ == '__main__':
    kit.run(PersonBeingCarried)
