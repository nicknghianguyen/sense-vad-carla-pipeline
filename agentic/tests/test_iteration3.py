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


if __name__ == '__main__':
    unittest.main()
