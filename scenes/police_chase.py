"""police_chase: a suspect sprints along the sidewalk with two police officers running after them
(2026-10-20: the street route was removed; everyone stays on the sidewalk).

Ported from the phase-1 notebook ped-chaos/chase.ipynb (suspect + two police walkers, all at 4.62 m/s along +x).
Optimised: police skins by blueprint ID (kit.POLICE_IDS) instead of list indices 34/35, the police pursue the
suspect's live position, the suspect weaves and cuts across the road, kerb step-up, a tick-based timeline and a
nominal twin.

Before  : (phase 2) nobody stands frozen: until the trigger the suspect strolls back and forth near their spot
          and the officers patrol a few metres behind (kit.Idler); then all walk toward the ego for 2-4 s,
          the officers closing in a little.
Anomaly : the suspect breaks into a sprint toward the ego, weaving; the officers react 0.3-0.8 s later and chase
          4-7 m behind. Route per seed (phase 2):
          'sidewalk' = the whole chase stays on the sidewalk, dodging between the kerb and building lines (an
          anomaly that does not disturb the traffic); 'street' = the suspect cuts across the street in front of
          the ego.
Nominal : the same strolling and walking; the three just keep walking along the sidewalk (officers on patrol).
Label   : anomaly from the sprint start to the end of the clip.
"""
import carla

import kit
import scene_utils as su


class PoliceChase(kit.Scene):
    NAME = CATEGORY = 'police_chase'
    WEATHERS = ['ClearSunset', 'CloudyNoon', 'WetNoon', 'ClearNoon', 'HardRainSunset']
    AFTER, HOLD = 22.0, 18.0
    TRIGGER_DIST = 34.0     # (phase 1; unused)
    DESCRIPTION = {'anomaly': 'a person sprints along the sidewalk with two police officers chasing them',
                   'nominal': 'a pedestrian and two police officers walk along the sidewalk'}

    def randomize(self):
        r = self.rng
        self.sus_a = r.uniform(16.0, 20.0)
        self.gaps = [r.uniform(4.0, 5.5), r.uniform(6.0, 7.5)]
        self.d = r.uniform(-1.8, -1.2)
        self.v_run = r.uniform(4.3, 5.2)
        self.v_cop = [r.uniform(4.0, 4.8), r.uniform(3.8, 4.6)]
        self.v_walk = r.uniform(1.1, 1.4)
        self.cross_at = r.uniform(2.5, 4.0)          # s after the sprint start: cut across the street
        self.weave = r.uniform(0.2, 0.35)
        self.lead = r.uniform(0.3, 1.0)
        self.sus_bp = kit.pick_walkers(self.ctx, 'adult', 1)[0]
        cops = [b for b in su.walker_bps(self.ctx.world, 'adult') if b.id in kit.POLICE_IDS]
        self.cop_bps = (r.sample(cops, 2) if len(cops) >= 2
                        else kit.pick_walkers(self.ctx, 'adult', 2, exclude=(self.sus_bp.id,)))
        # phase 2: drawn last so the draws above are unchanged
        r.random()                                   # (was: sidewalk/street route draw; kept for the other draws)
        self.route = 'sidewalk'                      # 2026-10-20: the chase stays on the sidewalk
        w = self.site.walk_w + 0.7                   # phase 2c: swerve lines inside the clear walkway
        self.dodge = [r.uniform(-(w - 0.7), -0.5) for _ in range(4)]    # sidewalk lines the suspect swerves to
        self.dodge_every = r.uniform(1.2, 2.0)                          # s between swerves
        # phase 2b (drawn last again): activity before the sprint instead of standing still
        self.pre_walk = r.uniform(2.0, 4.0)          # s of normal walking between the trigger+lead and the sprint
        self.cop_close = r.uniform(1.05, 1.15)       # officers walk a bit faster: they close in on the suspect
        self.react = r.uniform(0.3, 0.8)             # officers start running this long after the suspect
        self.idle_seeds = [r.randrange(1 << 30) for _ in range(3)]

    def setup(self):
        s = self.site
        yaw = kit.yaw_of(s.axis) + 180.0
        self.sus = kit.spawn_walker(self.ctx, self.sus_bp, s.at(self.sus_a, self.d), yaw)
        self.cops = [kit.spawn_walker(self.ctx, bp, s.at(self.sus_a + g, self.d + (0.5 if k else -0.4)), yaw)
                     for k, (bp, g) in enumerate(zip(self.cop_bps, self.gaps))]
        self.tracked = [('suspect', self.sus), ('police0', self.cops[0]), ('police1', self.cops[1])]
        self.phase, self.k, self.cornered = 'wait', 0, False
        self.fwd = carla.Vector3D(-s.axis.x, -s.axis.y, 0.0)
        self.cop_d = [self.d - 0.4, self.d + 0.5]
        self.idlers = [kit.Idler(self.ctx, self.sus, self.sus_a, self.d, self.idle_seeds[0])] + \
                      [kit.Idler(self.ctx, c, self.sus_a + g, cd, sd, span=(1.0, 2.5), v=(0.5, 0.9))
                       for c, g, cd, sd in zip(self.cops, self.gaps, self.cop_d, self.idle_seeds[1:])]

    def update(self, i, t):
        s, fwd = self.site, self.fwd
        if self.phase == 'wait':                        # strolling / patrolling near their spots
            for idl in self.idlers:
                idl.update(self.kerb, i)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase, self.k = 'walk', 0
            return self.phase
        if self.phase == 'walk':                        # all walk toward the ego; the officers close in a little
            self.k += 1
            self.go(self.sus, -1, self.d, self.v_walk)
            for c, cd in zip(self.cops, self.cop_d):
                self.go(c, -1, cd, self.v_walk * self.cop_close)
            if self.k >= self.ctx.ticks(self.pre_walk):
                self.phase, self.k = 'go', 0
                self.mark_start(i)
            return self.phase
        self.k += 1
        if not self.anomaly:
            self.go(self.sus, -1, self.d, self.v_walk)
            for c, cd in zip(self.cops, self.cop_d):
                self.go(c, -1, cd, self.v_walk * 0.95)
            return 'patrol'
        sl = self.sus.get_location()
        if self.route == 'sidewalk':                    # stay on the sidewalk, swerving between lines
            line = self.dodge[(self.k // max(1, self.ctx.ticks(self.dodge_every))) % len(self.dodge)]
            d = kit.sway(s.follow(sl, -1, line, ahead=2.5), self.rng, self.weave)
        elif self.k < self.ctx.ticks(self.cross_at):
            d = kit.sway(s.follow(sl, -1, self.d), self.rng, self.weave)
        else:                                          # cut diagonally across the road
            f, tr = s.follow(sl, -1, self.d), s.to_road_at(sl)
            d = su.unit2d(carla.Location(0, 0, 0), carla.Location(f.x * 0.7 + tr.x, f.y * 0.7 + tr.y, 0))
        # phase 2c: at a block end the suspect is cornered and gives up (it used to be stopped on the kerb line by
        # the sidewalk guard and the officers ran into it - all three got wedged for the rest of the clip)
        if not self.cornered and kit.road_ahead(self.sus, d):
            self.cornered = True
        if self.cornered:
            kit.stand(self.sus, face=su.unit2d(sl, self.cops[0].get_location()))
        else:
            kit.walk(self.sus, d, self.v_run)
            self.kerb.update(self.sus, d, i)
        v_sus = su.speed(self.sus)
        for c, v, cd in zip(self.cops, self.v_cop, self.cop_d):
            if self.k < self.ctx.ticks(self.react):     # a glance at the fleeing suspect, still walking
                self.go(c, -1, cd, self.v_walk)
                continue
            cl = c.get_location()
            dc, gap = su.unit2d(cl, sl), su.dist2d(cl, sl)
            if gap < 1.3:                               # caught up: hold position next to the suspect
                kit.stand(c, face=dc)
                continue
            if gap < 3.0:                               # ease off instead of running into the suspect
                v = min(v, v_sus + 1.2 * (gap - 1.3))
            kit.walk(c, dc, max(0.8, v))
            self.kerb.update(c, dc, i)
        return 'cornered' if self.cornered else 'chase'

    def meta(self):
        return {'chase_route': self.route, 'pre_walk_s': round(self.pre_walk, 2),
                'police_react_s': round(self.react, 2), 'suspect_cornered': self.cornered}

    CCTV_FROM = 'hi'        # the runner heads toward the ego: film from beyond, looking back

    def cctv_focus(self):
        # from the officers' start to ~10 m past the sprint's first seconds (the chase runs toward the ego)
        _, ka = self.key()
        return ka - 20.0, self.sus_a + max(self.gaps) + 1.0, -2.5, 0.3

    def key(self):
        return (self.lead + self.pre_walk + 2.0,
                self.sus_a - self.v_walk * self.pre_walk - self.v_run * 2.0)


if __name__ == '__main__':
    kit.run(PoliceChase)
