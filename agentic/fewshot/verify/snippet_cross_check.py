"""Verification scene for the few-shot snippets idle_before_trigger + cross_road + stop_at_block_end.
NOT a few-shot example (never shown to the agents): it only proves the snippets work in CARLA.
Anomaly: the walker strolls, then crosses the road to the far sidewalk. Nominal: walks along the sidewalk, stops at
the block end."""
import carla

import kit
import scene_utils as su


class SnippetCrossCheck(kit.Scene):
    NAME = CATEGORY = 'snippet_cross_check'
    DESCRIPTION = {'anomaly': 'a pedestrian crosses mid-block', 'nominal': 'a pedestrian walks along the sidewalk'}
    AFTER = 22.0
    ALLOW_STREET = True
    ONCOMING = 0
    CLEAR_OPP_LANE = True
    LAYOUTS = [('right', False), ('left', False)]

    def randomize(self):
        r = self.rng
        self.cross_a = r.uniform(4.0, 8.0)
        self.d = r.uniform(-1.4, -0.9)
        self.v_walk = r.uniform(1.1, 1.4)
        self.v_cross = r.uniform(1.4, 1.8)
        self.lead = r.uniform(0.5, 1.0)
        self.walk_s = r.uniform(1.5, 2.5)
        (self.w_bp,) = kit.pick_walkers(self.ctx, 'adult', 1)

    def setup(self):
        s = self.site
        self.d = max(self.d, -(s.walk_w - 0.25))
        self.w = kit.spawn_walker(self.ctx, self.w_bp, s.at(self.cross_a, self.d), kit.yaw_of(s.axis) + 180.0)
        self.tracked = [('walker', self.w)]
        self.idler = kit.Idler(self.ctx, self.w, self.cross_a, self.d, self.ctx.args.seed * 7919 + 17)
        self.phase, self.cross_dir, self.at_end = 'wait', None, False

    def update(self, i, t):
        s = self.site
        if self.phase == 'wait':
            self.idler.update(self.kerb, i)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase = 'walk'
            return self.phase
        loc = self.w.get_location()
        if self.anomaly and t >= self.ctx.ticks(self.lead + self.walk_s):
            self.phase = 'cross'
            if self.cross_dir is None:
                self.cross_dir = s.to_road_at(loc)
                self.mark_start(i)
            if s.kerb_dist(loc) < s.road_width + 2.0:
                kit.walk(self.w, self.cross_dir, self.v_cross)
                self.kerb.update(self.w, self.cross_dir, i)
            else:
                ax = s.axis_at(loc)
                kit.walk(self.w, carla.Vector3D(ax.x, ax.y, 0.0), self.v_walk)
            return self.phase
        dirn = s.follow(loc, -1, self.d)
        if not self.at_end and kit.road_ahead(self.w, dirn):
            self.at_end = True
        if self.at_end:
            kit.stand(self.w)
        else:
            self.go(self.w, -1, self.d, self.v_walk)
        return self.phase

    def key(self):
        return self.lead + self.walk_s + 2.0, self.cross_a - self.v_walk * self.walk_s

    def cctv_focus(self):
        _, a = self.key()
        return a - 8.0, a + 8.0, -2.0, self.site.road_width + 2.0


if __name__ == '__main__':
    kit.run(SnippetCrossCheck)
