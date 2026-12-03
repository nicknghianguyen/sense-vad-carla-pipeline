"""scene_template: a working example scene to copy when making a new one (see HOW_TO_CREATE_SCENES.md).

Story (anomaly)
  A pedestrian walks along the sidewalk toward the ego car, stopping now and then (checking a phone). A second
  person tails them 3-5 m behind: when the pedestrian stops, the follower stops too, keeps the gap, and walks on
  when they walk on (following / stalking).
Nominal twin
  The same two people, the same walk and the same stops for the first pedestrian; the second person is just
  another passer-by walking the other way.
Label
  anomaly from the follower's first mirrored stop to the end of the clip.

Run (CARLA server on localhost:2000)
  python3 scene_template.py --seed 0 --variant anomaly                 # live dashcam window
  python3 scene_template.py --seed 0 --variant nominal --view both --frames none --no-display
  python3 scene_template.py --seed 0 --preview                         # stills every 2 s, quick check

To make your own scene: copy this file to <your_scene>.py, rename the class, set NAME/CATEGORY/DESCRIPTION,
then rewrite randomize() / setup() / update() / key() / cctv_focus(). Everything else (site, weather, ego car,
background, cameras, recording, labels.json) is done by kit.run().
"""
import carla

import kit
import scene_utils as su


class SceneTemplate(kit.Scene):
    # ── identity ── NAME is the output folder (<out>/<NAME>/<variant>_<seed>/) and seeds the random draws:
    # changing it later changes every clip of the scene (see SEED_NAME in child_abduction.py for a safe rename)
    NAME = CATEGORY = 'scene_template'
    DESCRIPTION = {'anomaly': 'a person follows a pedestrian at a short distance, stopping whenever they stop',
                   'nominal': 'a pedestrian walks along the sidewalk with short stops; another person walks past'}
    # ── settings kit.run() reads (all optional; defaults in kit.Scene) ──
    WEATHERS = ['ClearNoon', 'CloudySunset', 'WetNoon', 'CloudyNoon', 'ClearSunset']   # seeds 0-4; 5+ random
    AFTER = 26.0          # clip length after the trigger (simulated s)
    # LAYOUTS: which sidewalk and direction, cycled per seed. ('right', False) = near sidewalk, people walk
    # toward the ego; ('left', ...) = far sidewalk; mirrored True = they walk away from the ego.
    LAYOUTS = [('right', False), ('left', True), ('right', True), ('left', False)]

    @staticmethod
    def add_args(ap):
        # scene-specific command-line options
        ap.add_argument('--stalk-gap', type=float, default=None,
                        help='follower distance behind the pedestrian (m); default: drawn from the seed (3-5 m)')

    def randomize(self):
        # Draw EVERY random number here, before any actor exists, in the same order for both variants:
        # the nominal twin then gets the same people, speeds and timing (only update() branches on self.anomaly).
        r = self.rng
        self.start_a = r.uniform(10.0, 14.0)     # metres along the road from the site centre (+ = ego's heading)
        self.d = r.uniform(-1.6, -1.0)           # metres from the kerb (- = sidewalk, + = street)
        self.v = r.uniform(1.1, 1.4)             # walking speed (m/s)
        self.gap = r.uniform(3.0, 5.0)
        if self.ctx.args.stalk_gap is not None:  # override AFTER the draw, so the other draws don't shift
            self.gap = self.ctx.args.stalk_gap
        n_stops = r.randint(2, 3)
        # victim timeline: walk, stop, walk, stop, ..., walk (seconds)
        self.plan = []
        for _ in range(n_stops):
            self.plan += [('walk', r.uniform(2.0, 3.5)), ('stop', r.uniform(1.2, 2.2))]
        self.plan.append(('walk', 60.0))
        self.react = r.uniform(0.3, 0.7)         # follower's delay before mirroring a stop
        self.lead = r.uniform(0.5, 1.5)          # seconds after the trigger before the walk starts
        self.victim_bp, self.other_bp = kit.pick_walkers(self.ctx, 'adult', 2)

    def setup(self):
        # Spawn actors around self.site (works on either sidewalk and mirrored; see the guide's "site frame").
        s = self.site
        self.d = max(self.d, -(s.walk_w - 0.25))   # stay inside the clear walkway (no cafe tables / walls)
        yaw = kit.yaw_of(s.axis) + 180.0           # facing the ego (walking toward it = sign -1)
        self.victim = kit.spawn_walker(self.ctx, self.victim_bp, s.at(self.start_a, self.d), yaw)
        self.other = kit.spawn_walker(self.ctx, self.other_bp, s.at(self.start_a + self.gap, self.d), yaw)
        self.tracked = [('victim', self.victim), ('follower', self.other)]   # written to labels.json tracks
        # before the trigger nobody stands frozen: short strolls around their start spots (own RNG streams)
        seed = self.ctx.args.seed * 7919
        self.idlers = [kit.Idler(self.ctx, self.victim, self.start_a, self.d, seed + 17),
                       kit.Idler(self.ctx, self.other, self.start_a + self.gap, self.d, seed + 29)]
        self.phase, self.step_i, self.step_k, self.stopped_k = 'wait', 0, 0, None

    def update(self, i, t):
        """Called every tick. i = frame index, t = ticks since the trigger (None before it). Return a status
        string for the live window."""
        s, ctx = self.site, self.ctx
        if self.phase == 'wait':
            for idler in self.idlers:
                idler.update(self.kerb, i)
            if t is not None and t >= ctx.ticks(self.lead):
                self.phase = 'walk'
            return self.phase

        # ── pedestrian (identical in both variants) ──
        kind, dur = self.plan[self.step_i]
        self.step_k += 1
        if self.step_k >= ctx.ticks(dur) and self.step_i < len(self.plan) - 1:
            self.step_i, self.step_k = self.step_i + 1, 0
            kind = self.plan[self.step_i][0]
        if kind == 'walk':
            self.go(self.victim, -1, self.d, self.v)   # -1 = toward the ego along the (curved) sidewalk
            self.stopped_k = None
        else:
            kit.stand(self.victim)
            self.stopped_k = 0 if self.stopped_k is None else self.stopped_k + 1

        # ── second person: follower (anomaly) or passer-by (nominal) ──
        if self.anomaly:
            behind = s.along(self.other.get_location()) - s.along(self.victim.get_location())
            if self.stopped_k is not None and self.stopped_k >= ctx.ticks(self.react):
                kit.stand(self.other, face=su.unit2d(self.other.get_location(), self.victim.get_location()))
                self.mark_start(i)                       # first mirrored stop = start of the anomaly label
            else:
                err = behind - self.gap                  # > 0: fallen behind -> speed up a little
                self.go(self.other, -1, self.d, max(0.0, min(1.9, self.v * (1.0 + 0.6 * err))))
        else:
            self.go(self.other, +1, self.d, self.v)      # walks the other way, past and out of the scene
        # self.mark_end(i) would close the label early; without it the anomaly runs to the end of the clip
        return f'{self.phase} {kind}'

    def key(self):
        """(seconds after the trigger, along-position) of the key moment - here the first stop. kit.run() starts
        the scene clock so the ego is ~VIEW_GAP (25 m) before that spot when it happens. Must match the timeline:
        if it is too early the ego passes before the event (see docs/LESSONS.md, cyclist_bag_abandonment)."""
        t_walk = self.plan[0][1]
        return self.lead + t_walk + self.react, self.start_a - self.v * t_walk

    def cctv_focus(self):
        """(a_lo, a_hi, d_lo, d_hi): the area the CCTV must show, in site coordinates."""
        _, a_key = self.key()
        a_end = self.start_a - self.v * sum(dur for kind, dur in self.plan[:-1] if kind == 'walk') - 6.0
        return a_end, self.start_a + self.gap + 2.0, -2.0, 0.3

    def meta(self):
        """Extra fields for labels.json."""
        return {'stalk_gap_m': round(self.gap, 2), 'victim_plan': [[k, round(d, 2)] for k, d in self.plan[:-1]],
                'walk_speed_mps': round(self.v, 2)}


if __name__ == '__main__':
    kit.run(SceneTemplate)
