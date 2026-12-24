"""Regression tests for the iteration-3 evaluator fixes (failures found in runs/comparison_3cases_iteration2_20261215)."""
import importlib.util
import json
import math
import unittest
from pathlib import Path

from agentic import evidence
from agentic.config import Config, REPO
from agentic.generation_v2 import motion_notes
from agentic.motion_checks import evaluate
from agentic.orchestrator import gate_category

ITER2 = REPO / 'runs/comparison_3cases_iteration2_20261215'


def turning_ego_weaving_bike(amp=0.7, n=300, dt=.1):
    """Ego drives south then turns east (like Town10HD road 5 -> junction); the bike rides straight south past the
    point where the ego leaves, weaving with peak-to-peak 2*amp."""
    rows = []
    for i in range(n):
        t = i * dt
        ey = 100 - 3.5 * t
        ex, ey = (-104.0, ey) if ey > 35 else (-104.0 + (35 - ey), 35.0)
        by = 70 - 3.6 * t
        bx = -103.8 + amp * math.sin(2 * math.pi * t / 3.5)
        rows.append([['ego', ex, ey, 0, 3.5], ['bike', bx, by, 0, 3.6]])
    probe = {'every': 1, 'roles': {'bike': [[i, 'Driving', 5, -2, 'road'] for i in range(n)],
                                   'ego': [[i, 'Driving', 5, -2, 'road'] for i in range(n)]}}
    return {'sim_dt': dt, 'trigger_frame': 0, 'tracks': rows, 'road_probe': probe}


class TestLineFrame(unittest.TestCase):
    def test_actor_beyond_ego_turn_is_not_read_as_lateral(self):
        L = turning_ego_weaving_bike()
        span = evaluate(L, 'bike', 'lateral_span_m')[0]
        self.assertAlmostEqual(span, 1.4, delta=0.2)          # iteration 2 measured ~14 m here
        self.assertGreaterEqual(evaluate(L, 'bike', 'lateral_reversals')[0], 4)
        self.assertGreater(evaluate(L, 'bike', 'forward_progress_m')[0], 90)

    def test_straight_rider_has_no_reversals(self):
        L = turning_ego_weaving_bike(amp=0.0)
        self.assertLess(evaluate(L, 'bike', 'lateral_span_m')[0], .1)
        self.assertEqual(evaluate(L, 'bike', 'lateral_reversals')[0], 0)

    def test_motion_summary_uses_line_frame_for_along_road_mover(self):
        L = turning_ego_weaving_bike()
        across = [abs(r['across_m']) for r in evidence.motion_summary(L, 'bike')]
        self.assertLess(max(across), 1.6)

    def test_crossing_pedestrian_keeps_route_frame(self):
        n = 80
        rows = [[['ego', -50 + i * .3, 0, 0, 3], ['ped', 0, -6 + min(i, 50) * .14, 0, 1.4]] for i in range(n)]
        L = {'sim_dt': .1, 'trigger_frame': 0, 'tracks': rows}
        last = evidence.motion_summary(L, 'ped')[-1]
        self.assertAlmostEqual(abs(last['across_m']), 7.0, delta=.3)


class TestOnsetLane(unittest.TestCase):
    def labels(self, lead_lane=(5, -2), side=0.0):
        n = 100
        rows = [[['ego', -30 + i * .4, 0, 0, 4], ['lead', -5 + i * .5, side, 0, 5]] for i in range(n)]
        return {'sim_dt': .1, 'trigger_frame': 0, 'anomaly_start_frame': 40, 'tracks': rows,
                'road_probe': {'every': 1, 'roles': {
                    'lead': [[i, 'Driving', lead_lane[0], lead_lane[1], 'road'] for i in range(n)],
                    'ego': [[i, 'Driving', 5, -2, 'road'] for i in range(n)]}}}

    def test_same_lane_or_road_seam_passes(self):
        self.assertEqual(evaluate(self.labels(), 'lead', 'ahead_same_lane_at_onset')[0], 1)
        self.assertEqual(evaluate(self.labels((811, 1)), 'lead', 'ahead_same_lane_at_onset')[0], 1)

    def test_other_lane_fails(self):
        self.assertEqual(evaluate(self.labels((5, -1), side=3.5), 'lead', 'ahead_same_lane_at_onset')[0], 0)

    def test_without_onset_or_key_is_missing_evidence(self):
        L = self.labels(); del L['anomaly_start_frame']
        self.assertIsNone(evaluate(L, 'lead', 'ahead_same_lane_at_onset')[0])
        L['key_moment_s'] = 4.0
        self.assertEqual(evaluate(L, 'lead', 'ahead_same_lane_at_onset')[0], 1)


class TestGatesAndChecks(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(gate_category('no anomaly frames were labelled: x'), 'labels')
        self.assertEqual(gate_category('cctv camera: the main actor "a" is in view only 0 s'), 'visibility')
        self.assertEqual(gate_category('track check failed: stop_after_motion_s(a) = 0, need >= 3'), 'timing')
        self.assertEqual(gate_category('track check failed: lateral_reversals(a) = 0, need >= 2'), 'behavior')

    def test_no_window_does_not_also_report_zero_visibility(self):
        from agentic.orchestrator import Run
        from agentic.spec import Spec
        r = Run.__new__(Run)
        r.cfg, r.spec = Config(), Spec(title='t', anomaly_rules=['x'], nominal_rules=['y'], camera='cctv')
        fails = r.gates({'anomaly_start_frame': None, 'cctv': {'visible_s': 0}})
        self.assertEqual(len(fails), 1)
        self.assertIn('could not be evaluated', fails[0])

    def test_cctv_distance_limit(self):
        cam = {'world_to_camera': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
               'K': [[640, 0, 640], [0, 640, 360], [0, 0, 1]], 'width': 1280, 'height': 720}
        L = {'cameras': {'cctv': cam}, 'tracks': [[['a', 50.0, 0.0, 0.0, 0]]]}
        old = evidence.CCTV_MAX_DIST
        try:
            self.assertTrue(evidence.visible(L, 0, 'a', 'cctv')[0])
            evidence.CCTV_MAX_DIST = 40.0
            self.assertFalse(evidence.visible(L, 0, 'a', 'cctv')[0])
        finally:
            evidence.CCTV_MAX_DIST = old


class TestRevisionIsolation(unittest.TestCase):
    @unittest.skipUnless((ITER2 / 'source_snapshot/agentic/generation_v2.py').exists(), 'no iteration-2 snapshot')
    def test_revision2_notes_byte_identical(self):
        spec = importlib.util.spec_from_file_location('gv2_snap', ITER2 / 'source_snapshot/agentic/generation_v2.py')
        snap = importlib.util.module_from_spec(spec); spec.loader.exec_module(snap)
        from agentic.spec import load_spec
        for case in ('lead_braking', 'cyclist_weaving', 'pedestrian_cross_stop'):
            s = load_spec(ITER2 / case / 'spec.json')
            self.assertEqual(motion_notes(s, 2), snap.motion_notes(s), case)

    def test_revision3_has_no_conflicting_car_integration(self):
        class S:
            anomaly_rules = ['A passenger car brakes abruptly to a complete stop.']
            title = 'lead car brakes'
        self.assertNotIn('self.a += speed_mps', motion_notes(S(), 3))
        self.assertIn('t=None until the TRIGGER', motion_notes(S(), 3))


class TestObserverMotion(unittest.TestCase):
    def run_describe(self, motion):
        from agentic import agents
        cfg = Config(); cfg.observer_motion = motion
        sent = []

        class LLM:
            calls = 0
            def chat(self, messages, *a, **kw):
                sent.append(messages)
                return '{"images": [{"id": 1, "where": "road", "motion": "stationary", "doing": "x"}]}'
        aud = agents.Auditor(LLM(), cfg)
        out = aud.describe([{'neutral': 'n', 'path': None}])
        return sent[0], out

    def test_off_keeps_prompt(self):
        from agentic import agents
        msgs, _ = self.run_describe(False)
        self.assertEqual(msgs[0]['content'], agents.DESCRIBE_SYS)
        self.assertIn(agents.DESCRIBE_SCHEMA, json.dumps(msgs[1]['content']).replace('\\"', '"'))

    def test_on_asks_for_motion(self):
        msgs, out = self.run_describe(True)
        self.assertIn('STRIPS', msgs[0]['content'])
        self.assertEqual(out[0]['motion'], 'stationary')


class TestStaticTypeChecks(unittest.TestCase):
    SRC = '''import carla
import kit
import scene_utils as su

class S(kit.Scene):
    NAME = CATEGORY = 's'
    def randomize(self): pass
    def setup(self): pass
    def update(self, i, t):
        %s
        return ''
    def key(self): return 1.0, 0.0
'''

    def errs(self, line):
        from agentic import codecheck
        return [e for e in codecheck.check(self.SRC % line) if 'walk(' in e or 'unit2d' in e]

    def test_iteration3_crashes_are_caught(self):
        self.assertTrue(self.errs('d = su.unit2d(b.x - a.x, b.y - a.y)'))
        self.assertTrue(self.errs("kit.walk(self.ped, 'left', 1.0)"))

    def test_valid_calls_pass(self):
        self.assertFalse(self.errs('d = su.unit2d(self.a.get_location(), self.b)'))
        self.assertFalse(self.errs('kit.walk(self.ped, self.site.to_road_at(self.ped.get_location()), 1.0)'))


class TestJudgeUsesChecks(unittest.TestCase):
    """Iteration 4: the judge is told the measured checks decide motion/timing rules; off = iteration-3 prompt."""
    def run_audit(self, on):
        from agentic import agents
        cfg = Config(); cfg.judge_uses_checks = on
        sent = []

        class LLM:
            calls = 0
            def chat(self, messages, *a, **kw):
                sent.append(messages)
                if len(sent) == 1:
                    return '{"images": [{"id": 1, "where": "lane", "doing": "driving"}, {"id": 2, "where": "lane", "doing": "driving"}]}'
                if 'nominal_clean' in json.dumps(messages) and len(sent) == 3:
                    return '{"nominal_clean": true, "reason": "ok"}'
                return ('{"frame_notes": [], "scores": {"rule_compliance": 5, "anomaly_visible": 5, "realism": 5, '
                        '"label_alignment": 5}, "rules": {"A1": "pass"}, "issues": [], "verdict": "pass", "summary": "s"}')

        class Spec:
            nominal_rules = ['car keeps driving']
            def as_prompt(self): return 'request'
        idea = {'anomaly_story': 'car brakes', 'nominal_story': 'car drives', 'main_role': 'car'}
        checks = [{'ok': True, 'message': 'stop_after_motion_s = 5.3 >= 3', 'check': {'variant': 'anomaly'}},
                  {'ok': True, 'message': 'stop_after_motion_s = 0 <= 0.5', 'check': {'variant': 'nominal'}}]
        frame = {'caption': 'c', 'neutral': 'n', 'path': None}
        out = agents.Auditor(LLM(), cfg).audit(Spec(), idea, {}, [frame], [frame], checks)
        return sent, out

    def test_off_keeps_iteration3_prompt(self):
        from agentic import agents
        sent, _ = self.run_audit(False)
        self.assertEqual(sent[1][0]['content'], agents.AUDIT_SYS)
        judge = json.dumps(sent[1][1]['content'])
        self.assertIn('Judge the clip from these descriptions and the measurements only.', judge)
        self.assertNotIn('How to weigh the evidence', judge)
        self.assertNotIn('Track checks of this clip', json.dumps(sent[2]))
        self.assertNotIn('the track check is right', json.dumps(sent[2]))

    def test_on_gives_checks_authority_over_motion(self):
        from agentic import agents
        sent, out = self.run_audit(True)
        self.assertEqual(sent[1][0]['content'], agents.AUDIT_SYS + agents.CHECKS_SYS)
        judge = json.dumps(sent[1][1]['content'])
        self.assertIn('How to weigh the evidence', judge)
        self.assertIn('PASS: stop_after_motion_s = 5.3', judge)
        twin = json.dumps(sent[2])
        self.assertIn('Track checks of this clip', twin)
        self.assertIn('stop_after_motion_s = 0 <= 0.5', twin)
        self.assertNotIn('5.3', twin)              # the twin call sees only the nominal checks
        self.assertIn('the track check is right', twin)
        self.assertEqual(out['verdict'], 'pass')

    def test_failing_check_still_forces_fail(self):
        from agentic import agents
        cfg = Config(); cfg.judge_uses_checks = True; cfg.blind_audit = False

        class LLM:
            calls = 0
            def chat(self, messages, *a, **kw):
                return ('{"frame_notes": [], "scores": {"rule_compliance": 5, "anomaly_visible": 5, "realism": 5, '
                        '"label_alignment": 5}, "rules": {}, "issues": [], "verdict": "pass", "summary": "s"}')

        class Spec:
            nominal_rules = []
            def as_prompt(self): return 'r'
        idea = {'anomaly_story': 'a', 'nominal_story': 'n', 'main_role': 'car'}
        out = agents.Auditor(LLM(), cfg).audit(Spec(), idea, {}, [{'caption': 'c', 'neutral': 'n', 'path': None}],
                                               (), [{'ok': False, 'message': 'm', 'check': {}}])
        self.assertEqual(out['verdict'], 'fail')



class TestCreatorSchemaV4(unittest.TestCase):
    def prompt(self, revision):
        from agentic import agents
        cfg = Config(); cfg.generation_revision = revision; cfg.use_fewshot = False
        sent = []

        class LLM:
            calls = 0
            def chat(self, messages, *a, **kw):
                sent.append(messages)
                return json.dumps({'ideas': [{'name': 'x', 'anomaly_story': 'a', 'nominal_story': 'n', 'main_role': 'car',
                                              'actors': [{'role': 'car'}], 'checks': [
                    {'metric': 'stop_after_motion_s', 'role': 'car', 'op': '>=', 'value': 3, 'variant': 'anomaly'},
                    {'metric': 'stop_after_motion_s', 'role': 'car', 'op': '<=', 'value': .5, 'variant': 'nominal'}]}]})

        class Spec:
            num_ideas, name, title = 1, 'x', 'lead car brakes'
            anomaly_rules = nominal_rules = []
            views = ['cctv']
            def as_prompt(self): return 'r'
        agents.SceneCreator(LLM(), cfg).propose(Spec())
        return json.dumps(sent[0][1]['content'])

    def test_revision3_keeps_example(self):
        self.assertIn('max_across_m\\", \\"role\\": \\"main_role_name', self.prompt(3))

    def test_revision4_has_no_copyable_check(self):
        p = self.prompt(4)
        self.assertNotIn('main_role_name', p)
        self.assertIn('a metric from the list that measures THIS anomaly', p)



class TestIteration4StaticChecks(unittest.TestCase):
    """Iteration 4/4b pedestrian failures: NameError, ctx alias attribute, ALLOW_STREET kwarg / missing."""
    SRC = TestStaticTypeChecks.SRC

    def errs(self, line, cls_extra='', needs_street=False):
        from agentic import codecheck
        src = self.SRC % line
        if cls_extra:
            src = src.replace("    NAME = CATEGORY = 's'\n", "    NAME = CATEGORY = 's'\n    %s\n" % cls_extra)
        return [e for e in codecheck.check(src, needs_street=needs_street)
                if 'not defined' in e or 'ALLOW_STREET' in e or 'is self.ctx' in e or 'argument(s)' in e]

    def test_undefined_local(self):
        self.assertTrue(self.errs('x = r.uniform(1, 2)'))
        self.assertFalse(self.errs('r = self.rng; x = [k for k in range(3)]; y = len(x) + carla.Location().x'))
        self.assertTrue(self.errs('y = math.pi'))   # the template does not import math

    def test_ctx_alias(self):
        self.assertTrue(self.errs('s, ctx = self.site, self.ctx; x = ctx.sim_dt'))
        self.assertTrue(self.errs('ctx = self.ctx; x = ctx.sim_dt'))
        self.assertFalse(self.errs('s, ctx = self.site, self.ctx; x = ctx.ticks(1.0)'))

    def test_allow_street(self):
        self.assertTrue(self.errs('kit.walk(self.p, self.d, 1.0, ALLOW_STREET=True)'))
        self.assertTrue(self.errs('pass', needs_street=True))
        self.assertFalse(self.errs('pass', 'ALLOW_STREET = True', needs_street=True))
        self.assertFalse(self.errs('pass'))

    def test_site_arity(self):
        self.assertTrue(self.errs('s = self.site; x = s.along(1.0, 2.0)'))
        self.assertTrue(self.errs('x = self.site.at(1.0)'))
        self.assertFalse(self.errs('s, c = self.site, self.ctx; x = s.along(s.at(1.0, -1.5)) + s.at(1.0, 2.0, 0.5).x'))

    def test_needs_street(self):
        from agentic.orchestrator import needs_street
        ped = {'main_role': 'p', 'actors': [{'role': 'p', 'kind': 'adult'}], 'checks': []}
        car = {'main_role': 'c', 'actors': [{'role': 'c', 'kind': 'car'}],
               'checks': [{'metric': 'in_road_s', 'role': 'c', 'op': '>=', 'value': 5}]}
        req = [{'metric': 'stopped_in_driving_lane_s', 'role': '$main', 'op': '>=', 'value': 3, 'variant': 'anomaly'}]
        self.assertTrue(needs_street(ped, req))
        self.assertFalse(needs_street(ped, [dict(req[0], variant='nominal')]))
        self.assertFalse(needs_street(car))

    def test_kit_scenes_still_clean(self):
        from agentic import codecheck
        for p in sorted((REPO / 'scenes').glob('*.py')):
            src = p.read_text()
            if 'kit.Scene' in src:
                self.assertFalse([e for e in codecheck.check(src) if 'not defined' in e or 'is self.ctx' in e
                                  or 'ALLOW_STREET' in e], p.name)



class TestObserverSalvage(unittest.TestCase):
    BROKEN = ('```json\n{"images": [{"id": 1, "where": "road", "doing": "riding"}]}\n'
              '{"id": 2, "where": "road", "doing": "riding"}]}\n{"id": 3, "where": "road", "doing": "riding"}]}\n```')

    def test_salvage_collects_every_entry(self):
        from agentic.agents import salvage_images
        self.assertEqual([d['id'] for d in salvage_images(self.BROKEN)['images']], [1, 2, 3])
        self.assertIsNone(salvage_images('no json here'))

    def test_describe_uses_salvage_without_retry(self):
        from agentic import agents
        calls = []

        class LLM:
            def chat(s, messages, *a, **kw):
                calls.append(1)
                return self.BROKEN
        out = agents.Auditor(LLM(), Config()).describe([{'neutral': 'n', 'path': None}] * 3)
        self.assertEqual(len(calls), 1)
        self.assertEqual([d['doing'] for d in out], ['riding'] * 3)


if __name__ == '__main__':
    unittest.main()


class TestDetrendBend(unittest.TestCase):
    def test_bend_removed_weave_kept(self):
        import math
        from agentic.motion_checks import detrend_bend
        bend = [(a, 0.002 * (a - 15) ** 2) for a in [i * 0.3 for i in range(100)]]      # ~0.45 m bow over 30 m
        weave = [(a, l + 0.6 * math.sin(a / 2.0)) for a, l in bend]                    # +-0.6 m weave on the bend
        span = lambda s: max(l for _, l in s) - min(l for _, l in s)
        self.assertGreater(span(bend), 0.4)
        self.assertLess(span(detrend_bend(bend)), 0.01)
        self.assertGreater(span(detrend_bend(weave)), 1.0)
        short = [(a * 0.05, l) for a, l in bend]                                        # < 10 m along: untouched
        self.assertEqual(detrend_bend(short), short)


class TestRulesFromChecks(unittest.TestCase):
    def chk(self, metric, ok, variant='anomaly'):
        return {'check': {'metric': metric, 'variant': variant}, 'ok': ok}

    def test_passing_checks_overrule_judge(self):
        from agentic.agents import decide_rules_from_checks
        out = {'rules': {'A1': 'pass', 'A2': 'fail', 'A3': 'pass'}, 'scores': {'rule_compliance': 1}}
        decide_rules_from_checks(out, [self.chk('lateral_span_m', True), self.chk('lateral_reversals', True)],
                                 {'A2': ['lateral_span_m', 'lateral_reversals'], 'N1': ['lateral_span_m']})
        self.assertEqual(out['rules']['A2'], 'pass')
        self.assertEqual(out['scores']['rule_compliance'], 5)
        self.assertEqual(out['rule_overrides'], {'A2': ['fail', 'pass']})
        self.assertNotIn('N1', out['rules'])                     # nominal checks absent: judge's value kept

    def test_failing_check_fails_rule_and_partial_coverage_ignored(self):
        from agentic.agents import decide_rules_from_checks
        out = {'rules': {'A1': 'pass', 'A2': 'pass'}, 'scores': {'rule_compliance': 5}}
        decide_rules_from_checks(out, [self.chk('lateral_span_m', False)], {'A2': ['lateral_span_m'],
                                 'A1': ['is_bicycle', 'lateral_span_m']})
        self.assertEqual(out['rules'], {'A1': 'pass', 'A2': 'fail'})
        self.assertEqual(out['scores']['rule_compliance'], 2)

    def test_off_by_default(self):
        from agentic.agents import decide_rules_from_checks
        from agentic.config import Config
        out = {'rules': {'A2': 'fail'}, 'scores': {'rule_compliance': 1}}
        decide_rules_from_checks(out, [self.chk('lateral_span_m', True)], Config().rule_checks)
        self.assertEqual(out['rules']['A2'], 'fail')

    def test_score_recomputed_without_change(self):
        from agentic.agents import decide_rules_from_checks
        out = {'rules': {'A1': 'pass', 'A2': 'pass'}, 'scores': {'rule_compliance': 1}}
        decide_rules_from_checks(out, [self.chk('lateral_span_m', True)], {'A2': ['lateral_span_m']})
        self.assertEqual(out['scores']['rule_compliance'], 5)
        self.assertNotIn('rule_overrides', out)


class TestBlueprintFind(unittest.TestCase):
    def test_find_argument_checked(self):
        from agentic import codecheck, knowledge as K
        from agentic.config import Config
        bps = K.blueprints(REPO / 'agentic/data/blueprints_0.9.12.json')
        if not bps:
            self.skipTest('no blueprint dump')
        bad = "class S:\n    def setup(self):\n        self.bike_id = 'bike_bicycle_01'\n" \
              "        bp = self.ctx.world.get_blueprint_library().find(self.bike_id)\n" \
              "        bp2 = self.ctx.world.get_blueprint_library().find('omafiets')\n"
        errs = [e for e in codecheck.check(bad, blueprints=bps) if 'blueprint' in e]
        self.assertEqual(len(errs), 2, errs)
        ok = bad.replace('bike_bicycle_01', 'vehicle.bh.crossbike').replace("'omafiets'", "'vehicle.gazelle.omafiets'")
        self.assertFalse([e for e in codecheck.check(ok, blueprints=bps) if 'blueprint' in e])

    def test_kit_scenes_have_no_bad_find(self):
        from agentic import codecheck, knowledge as K
        from agentic.config import Config
        bps = K.blueprints(REPO / 'agentic/data/blueprints_0.9.12.json')
        if not bps:
            self.skipTest('no blueprint dump')
        for p in sorted((REPO / 'scenes').glob('*.py')):
            self.assertFalse([e for e in codecheck.check(p.read_text(), blueprints=bps) if 'blueprint ids look' in e],
                             p.name)


class TestTrackJumps(unittest.TestCase):
    def labels(self, jump_at=None):
        T = []
        for i in range(60):
            x = 0.2 * i + (0.8 if jump_at is not None and i >= jump_at else 0.0)    # 5.1 m/s, + a 0.8 m jump
            T.append([['ego', 0.0, 50.0, 0.0], ['lead_car', x + 1.0, 1.0, 0.0]])
        return {'tracks': T, 'sim_dt': .039, 'trigger_frame': 0}

    def test_jump_flagged_smooth_not(self):
        from agentic.evidence import track_jumps
        self.assertEqual([j[0] for j in track_jumps(self.labels(30), 3.0)], ['lead_car'])
        self.assertEqual(track_jumps(self.labels(), 3.0), [])
        self.assertEqual(track_jumps(self.labels(30), 0.0), [])          # off by default
