"""crowd_chaos: groups of pedestrians chatting on the sidewalk suddenly panic and scatter: per seed either along
the sidewalk only (an anomaly that does not disturb the traffic) or in all directions with some into the street.

Ported from the phase-1 notebook ped-scenario/scenario5.ipynb (star layout + run), scenario6.ipynb and scenario6-2.ipynb
(talking groups, pairs, convergence, random scatter at 3-10 m/s). Optimised: groups face their centre (ring
layout), scatter directions/speeds are pre-drawn per seed so the run is reproducible, scatter speeds capped
at 3-6 m/s (10 m/s looked unnatural), kerb step-up for people running into the road, and a nominal twin.

Anomaly : 2-3 talking groups + a pair walking toward them; at the trigger moment everyone runs away from a
          common "danger" point. Route per seed (phase 2): 'sidewalk' = they flee along the sidewalk in both
          directions on staggered lines, nobody enters the road; 'street' = random directions, several cross.
          2026-10-21: each runs its 12-25 m flee distance + 5 s more, turning right (or left, if right is the
          street) onto the cross street's sidewalk at an intersection, then slows to a walk and stops.
Nominal : the same groups keep talking; the pair walks past; 1-2 people leave their group at walking pace.
Label   : anomaly from the scatter to the end of the clip.
"""
import math

import carla

import kit
import scene_utils as su


class CrowdChaos(kit.Scene):
    NAME = CATEGORY = 'crowd_chaos'
    WEATHERS = ['ClearNoon', 'CloudyNoon', 'ClearSunset', 'WetCloudyNoon', 'SoftRainNoon']
    AFTER, HOLD = 25.0, 19.0   # (2026-10-21: +3 s for the longer run)
    EXTRA_RUN = 5.0            # 2026-10-21: s of running on top of the old flee distance
    KEEP_OUT = 16.0
    DESCRIPTION = {'anomaly': 'groups of pedestrians suddenly panic and run away in all directions',
                   'nominal': 'groups of pedestrians stand and talk on the sidewalk; a couple walks past'}

    def randomize(self):
        r = self.rng
        n_groups = r.randint(2, 3)
        self.groups = []                               # (a, d, size)
        a = r.uniform(-1.0, 1.0)
        for _ in range(n_groups):
            # groups on the building side (ring radius 0.75 m); the pair passes on the kerb side
            # (phase 2c: kept inside the clear walkway, walk_w - on Town10HD they stood among cafe tables)
            gd = max(r.uniform(0.58, 0.68) * self.site.sw_width, 1.0)
            self.groups.append((a, -max(1.0, min(gd, self.site.walk_w - 0.75)), r.randint(3, 4)))
            a += r.uniform(3.5, 5.0)
        self.pair_a = a + r.uniform(4.0, 6.0)
        self.v_walk = r.uniform(1.1, 1.3)
        self.scatter_at = r.uniform(4.0, 6.0)
        self.danger = (r.uniform(-2.0, a), r.uniform(-4.0, -2.5))        # behind the crowd, on the building side
        n_people = sum(g[2] for g in self.groups) + 2
        self.speeds = [r.uniform(3.0, 6.0) for _ in range(n_people)]
        self.jitter = [r.uniform(-0.6, 0.6) for _ in range(n_people)]
        self.leavers = r.sample(range(n_people - 2), 2)
        self.lead = r.uniform(0.3, 1.0)
        self.bps = kit.pick_walkers(self.ctx, 'adult', n_people - 1) + kit.pick_walkers(self.ctx, 'child', 1)
        r.shuffle(self.bps)
        # phase 2: drawn last so the draws above are unchanged
        r.random()                                   # (was: sidewalk/street draw; kept for the other draws)
        self.route = 'sidewalk'                      # 2026-10-20: everyone flees along the sidewalk
        w = self.site.walk_w + 0.6                   # running lines inside the clear walkway
        self.flee_d = [r.uniform(-(w - 0.6), -0.5) for _ in range(n_people)]   # running lines on the sidewalk
        self.flee_sign = [r.choice([-1, 1]) for _ in range(n_people)]          # used when level with the danger
        # 2026-10-20: each person flees a limited distance, then slows, stops and looks back (on the sidewalk
        # route they all used to run to the block end, pile up at the kerb and get thrown by the physics)
        self.flee_dist = [r.uniform(12.0, 25.0) for _ in range(n_people)]

    def setup(self):
        s = self.site
        self.people, k = [], 0
        for a, d, n in self.groups:
            for loc, yaw in kit.ring(s.at(a, d), n, 0.75, phase=self.rng.uniform(0, 6.28)):
                self.people.append(kit.spawn_walker(self.ctx, self.bps[k], loc, yaw))
                k += 1
        to_ego = kit.yaw_of(s.axis) + 180.0
        for dd in (-0.45, -1.0):
            self.people.append(kit.spawn_walker(self.ctx, self.bps[k], s.at(self.pair_a, dd), to_ego))
            k += 1
        self.tracked = [(f'p{j}', p) for j, p in enumerate(self.people)]
        self.phase, self.k = 'wait', 0
        self.fwd = carla.Vector3D(-s.axis.x, -s.axis.y, 0.0)
        self.danger_loc = s.at(*self.danger)
        self.centres = []
        for a, d, n in self.groups:
            self.centres += [s.at(a, d)] * n
        # phase 2c: nobody freezes - the chatting groups shift and turn (kit.Fidget), the pair strolls until the
        # trigger (own RNG streams, so the scene's per-seed draws are unchanged)
        sd = self.ctx.args.seed * 7919 + 17
        self.fidgets = [kit.Fidget(p, c, sd + j, self.ctx.fps) for j, (p, c) in enumerate(zip(self.people, self.centres))]
        self.pair_idler = kit.Idler(self.ctx, self.people[-2], self.pair_a, -0.45, sd + 99,
                                    followers=[(self.people[-1], 0.0, -1.0)])

    def update(self, i, t):
        s, fwd = self.site, self.fwd
        if self.phase == 'wait' and (t is None or t < self.ctx.ticks(self.lead)):
            for fg in self.fidgets:
                fg.update()
            self.pair_idler.update(self.kerb, i)
            return 'talk'
        if self.phase == 'wait':
            self.phase, self.k = 'talk', 0
        self.k += 1
        groupies = self.people[:-2]
        pair = self.people[-2:]
        if self.phase == 'talk':
            for fg in self.fidgets:
                fg.update()
            for p, dd in zip(pair, (-0.45, -1.0)):
                self.go(p, -1, dd, self.v_walk)
            if self.k >= self.ctx.ticks(self.scatter_at):
                self.phase = 'scatter' if self.anomaly else 'calm'
                self.k_scatter = self.k
                self.mark_start(i)
        elif self.phase == 'scatter':
            if not hasattr(self, 'corner'):
                self.corner = [None] * len(self.people)    # heading after turning a corner (None = site frame)
                self.sign = [None] * len(self.people)
            el = (self.k - self.k_scatter) / self.ctx.fps
            for j, p in enumerate(self.people):
                pl = p.get_location()
                if self.route == 'sidewalk':
                    # flee along the sidewalk, away from the danger point (random side when level with it)
                    if self.sign[j] is None:
                        da = s.along(pl) - self.danger[0]
                        self.sign[j] = (1 if da > 0 else -1) if abs(da) > 1.0 else self.flee_sign[j]
                    if self.corner[j] is not None:          # round the corner: along the cross street's sidewalk
                        self.corner[j] = d = kit.sidewalk_heading(pl, self.corner[j])
                    else:
                        d = s.follow(pl, self.sign[j], self.flee_d[j])
                    d = kit.sway(d, self.rng, 0.15)
                else:
                    away = su.unit2d(self.danger_loc, pl)
                    ang = math.atan2(away.y, away.x) + self.jitter[j]
                    d = carla.Vector3D(math.cos(ang), math.sin(ang), 0.0)
                if kit.road_ahead(p, d):
                    # 2026-10-21: an intersection ahead - turn right onto the cross street's sidewalk and keep running
                    # (they used to stop at the kerb); left if the right side is the street; stop and look back only
                    # if both are road
                    right, left = carla.Vector3D(-d.y, d.x, 0.0), carla.Vector3D(d.y, -d.x, 0.0)
                    turn = None
                    if self.route == 'sidewalk':
                        turn = next((v for v in (right, left) if not kit.road_ahead(p, v, 1.5)), None)
                    if turn is None:
                        kit.stand(p, face=su.unit2d(pl, self.danger_loc))
                        continue
                    self.corner[j] = d = turn
                # each person runs for its old run time (flee_dist at its speed) + EXTRA_RUN s, then slows to a walk
                # for ~2.5 s and stops, looking back at the danger
                run_s = self.flee_dist[j] / self.speeds[j] + self.EXTRA_RUN
                if self.route == 'sidewalk' and el > run_s:
                    if el < run_s + 2.5:
                        kit.walk(p, d, 1.2)
                    else:
                        kit.stand(p, face=su.unit2d(pl, self.danger_loc))
                    continue
                kit.walk(p, d, self.speeds[j])
                self.kerb.update(p, d, i)
        elif self.phase == 'calm':
            for j, (p, c) in enumerate(zip(groupies, self.centres)):
                if j in self.leavers:
                    self.go(p, 1 if j % 2 else -1, -1.0, self.v_walk)
                else:
                    self.fidgets[j].update()
            for p, dd in zip(pair, (-0.45, -1.0)):
                self.go(p, -1, dd, self.v_walk)
        return self.phase

    def meta(self):
        return {'scatter_route': self.route}

    def cctv_focus(self):
        # the talking groups and the pair, plus the first metres of the scatter both ways
        return self.groups[0][0] - 8.0, self.pair_a + 6.0, -2.5, 0.3

    def key(self):
        return self.lead + self.scatter_at, 0.5 * (self.groups[0][0] + self.groups[-1][0])


if __name__ == '__main__':
    kit.run(CrowdChaos)
