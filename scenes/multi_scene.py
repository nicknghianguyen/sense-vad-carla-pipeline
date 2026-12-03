"""multi_scene: two or three anomaly scenarios happening along the same street in one clip.

Built from the ported classes (no new choreography): each component is an ordinary kit.Scene with its own site
view - its own side of the road (right / far side where the map allows it), direction (toward / away from the
ego, MirroredSite) and, for a second event on the same sidewalk, a 28 m shift along the road (ShiftedSite);
2026-10-21: whatever their sides, consecutive key moments are >= 15 m apart along the road (_space_out).
The ego meets the components in order: the clip's trigger and the ego's pacing come from the nearest one, the
others are started later so each key moment happens ~VIEW_GAP m ahead of the ego (it drives at 2/3 cruise
through all of them).

Anomaly : every component plays its anomaly.
Nominal : every component plays its nominal twin (same people, layout and timing, nothing anomalous).
Label   : anomaly from the first component's anomaly start to the end of the clip.
"""
import importlib

import kit

# sidewalk-based classes that compose cleanly (the collision car and the oncoming cyclist use the oncoming lane)
POOL = ['unattended_bag', 'bag_theft', 'object_drop', 'child_running_from_guardian', 'child_abduction',
        'police_chase', 'crowd_chaos', 'abnormal_person_behavior', 'cyclist_bag_abandonment']
SAME_SIDE_SHIFT = 28.0     # m between two events on the same sidewalk (each spans ~25 m)
MIN_GAP = 15.0             # m between consecutive key moments along the road, whatever their sides (2026-10-21)
V_EGO_MAX = 2.0 / 3.0 * 24.0 / 3.6   # fastest ego speed through the events (2/3 of the top 24 km/h cruise)
EGO_SPEED_EFF = 0.8        # measured: the ego averages ~80 % of its 2/3-cruise target between events (agent lag,
                           # curves); planning with the full speed made later events peak 34-44 m ahead, not ~25 m


def scene_class(name):
    mod = importlib.import_module(name)
    return next(v for v in vars(mod).values()
                if isinstance(v, type) and issubclass(v, kit.Scene) and v is not kit.Scene and v.NAME == name)


class MultiScene(kit.Scene):
    NAME = CATEGORY = 'multi_scene'
    WEATHERS = ['CloudyNoon', 'ClearSunset', 'WetNoon', 'ClearNoon', 'SoftRainSunset']
    LAYOUTS = [('right', False)]      # the runner's frame stays plain; each component picks its own layout
    KEEP_OUT = 20.0
    DESCRIPTION = {'anomaly': '', 'nominal': ''}

    def randomize(self):
        r, ctx = self.rng, self.ctx
        n = 3 if r.random() < 0.35 else 2
        names = r.sample(POOL, n)
        cfg = kit.SIDEWALK_SITES[ctx.args.site]
        real = ctx.real_site
        try:
            left = kit.SidewalkSite(ctx.cmap, cfg, real.s_mid, real.road_len, side='left') if cfg.get('left_ok') \
                else None
        except ValueError:
            left = None
        used = {'right': 0, 'left': 0}
        self.parts = []
        for k, name in enumerate(names):
            cls = scene_class(name)
            options = [l for l in cls.LAYOUTS if l[0] == 'right' or left is not None]
            # alternate sides when the far side is usable, so two events rarely share a sidewalk
            pref = [l for l in options if l[0] == ('left' if k % 2 else 'right')] or options
            side, mirrored = r.choice(pref)
            base = real if side == 'right' else left
            shift = SAME_SIDE_SHIFT * used[side]
            used[side] += 1
            view = kit.ShiftedSite(base, shift) if shift else base
            if mirrored:
                view = kit.MirroredSite(view)
            sub = cls(kit.SubCtx(ctx, view))
            sub.randomize()
            self.parts.append({'name': name, 'scene': sub, 'side': side, 'mirrored': mirrored, 'shift': shift,
                               'delay': 0.0, 'base': base})
        self._space_out()
        self.DESCRIPTION = {v: '; '.join(scene_class(p['name']).DESCRIPTION[v] for p in self.parts)
                            for v in ('anomaly', 'nominal')}
        self._planned = False

    def _view(self, p):
        view = kit.ShiftedSite(p['base'], p['shift']) if p['shift'] else p['base']
        return kit.MirroredSite(view) if p['mirrored'] else view

    def _real_key(self, p):
        kt, ka = p['scene'].key()
        return kt, self.ctx.real_site.along(p['scene'].site.lane_point(ka).transform.location)

    def _space_out(self):
        """2026-10-21 (user: multi_scene anomaly_004 "only has one type of anomaly"): events on opposite sides were only
        shifted apart when they shared a sidewalk, so 6/10 clips had two key moments within ~6 m - and a later one
        whose own timeline peaks late could not be delayed into place (delay >= 0), so it played out beside the ego
        (004: the collapse 4.5 s after the chase, ~8 m from the ego). In the order the ego meets them, each event is
        shifted along the road to >= MIN_GAP m past the previous one and far enough that, at the fastest ego speed,
        its key moment can be reached by delaying it (its timeline never runs late). The draws are unchanged: only
        the views move (randomize() does not depend on the position along the road)."""
        order = sorted(self.parts, key=lambda p: self._real_key(p)[1])
        prev_t, prev_a = self._real_key(order[0])
        for p in order[1:]:
            kt, ka = self._real_key(p)
            need = prev_a + max(MIN_GAP, (kt - prev_t) * V_EGO_MAX * EGO_SPEED_EFF + 3.0)
            if ka < need:
                p['shift'] += need - ka
                view = self._view(p)
                p['scene'].site = p['scene'].ctx.__dict__['site'] = view
                kt, ka = self._real_key(p)
            prev_t, prev_a = kt, ka

    def setup(self):
        self.tracked = []
        for k, p in enumerate(self.parts):
            p['scene'].setup()
            self.tracked += [(f"{k}_{p['name']}_{role}", a) for role, a in p['scene'].tracked]
        # real along-position of each key moment (the runner's frame is the plain right-side site)
        for p in self.parts:
            kt, ka = p['scene'].key()
            loc = p['scene'].site.lane_point(ka).transform.location
            p['key_t'], p['key_a'] = kt, self.ctx.real_site.along(loc)
        self.parts.sort(key=lambda p: p['key_a'])          # the ego meets them in this order
        self.oncoming = 0 if any(p['side'] == 'left' for p in self.parts) else 2

    def cctv_points(self):
        # every component's area (each in its own side / shifted / mirrored frame)
        return [pt for p in self.parts for pt in p['scene'].cctv_points()]

    def key(self):
        p = self.parts[0]
        return p['key_t'], p['key_a']

    def last_key_a(self):
        return self.parts[-1]['key_a']

    def _plan(self):
        """Delay each later component so its key moment comes when the ego (at 2/3 cruise after the first key
        moment) is VIEW_GAP m before it."""
        if self._planned:
            return
        v = self.ego.slow_factor * self.ego.kmh / 3.6 * EGO_SPEED_EFF
        t1, a1 = self.parts[0]['key_t'], self.parts[0]['key_a']
        for p in self.parts[1:]:
            p['delay'] = max(0.0, t1 + (p['key_a'] - a1) / v - p['key_t'])
        self._planned = True

    def after_s(self):
        self._plan()
        return max(type(p['scene']).AFTER + p['delay'] for p in self.parts)

    def hazards(self):
        return [a for p in self.parts for a in p['scene'].hazards()]

    def update(self, i, t):
        self._plan()
        states = []
        for p in self.parts:
            d = self.ctx.ticks(p['delay'])
            ts = None if t is None or t < d else t - d
            states.append(p['scene'].update(i, ts) or '')
        starts = [p['scene'].ev_start for p in self.parts if p['scene'].ev_start is not None]
        self.ev_start = min(starts) if starts else None
        return ' | '.join(states)

    def meta(self):
        comps = []
        for p in self.parts:
            sc = p['scene']
            comps.append({'class': p['name'], 'side': p['side'], 'mirrored': p['mirrored'], 'shift_m': p['shift'],
                          'delay_s': round(p['delay'], 2), 'key_moment_s': round(p['key_t'] + p['delay'], 2),
                          'key_moment_a': round(p['key_a'], 1), 'anomaly_start_frame': sc.ev_start,
                          'anomaly_end_frame': sc.ev_end, **sc.meta()})
        return {'components': comps, 'n_components': len(comps)}


if __name__ == '__main__':
    kit.run(MultiScene)
