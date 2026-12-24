"""Improvements made after the set-A held-out failures (2026-12-21); every one is behind a config flag."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentic import evidence
from agentic.agents import Auditor, FeedbackAgent, SceneSynthesizer, FEEDBACK_SCHEMA_CHECKS
from agentic.config import Config
from agentic.llm import ChatLLM, ScriptedLLM
from agentic.orchestrator import Run
from agentic.spec import Spec

SPEC = Spec(title='A cyclist rides along the sidewalk among pedestrians',
            anomaly_rules=['A cyclist rides a bicycle on the sidewalk, not on the road, ahead of the ego car.',
                           'The cyclist covers at least fifteen metres on the sidewalk.'],
            nominal_rules=['The cyclist rides the same route on the road instead of the sidewalk.'], camera='cctv')


def chk(metric, ok, op='==', value=0, variant='anomaly', role='cyclist'):
    return {'check': {'metric': metric, 'role': role, 'op': op, 'value': value, 'variant': variant}, 'ok': ok,
            'message': metric}


class TestFlagsOffByDefault(unittest.TestCase):
    def test_defaults(self):
        c = Config()
        self.assertEqual((c.llm_extra, c.revise_token_cap, c.lane_timeline, c.feedback_can_drop_checks,
                          c.twin_only_final), ({}, False, False, False, False))


class TestLLMExtra(unittest.TestCase):
    def test_extra_fields_sent(self):
        llm = ChatLLM('http://x/v1/chat/completions', 'm')
        llm.extra = {'dry_multiplier': 0.8}
        sent = {}

        class R:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({'choices': [{'finish_reason': 'stop', 'message': {'content': 'ok'}}]}).encode()

        def fake(req, timeout=None):
            sent.update(json.loads(req.data))
            return R()

        with mock.patch('urllib.request.urlopen', fake):
            self.assertEqual(llm.chat([{'role': 'user', 'content': 'hi'}]), 'ok')
        self.assertEqual(sent['dry_multiplier'], 0.8)


class TestReviseCap(unittest.TestCase):
    def test_cap(self):
        c = Config()
        s = SceneSynthesizer(None, c)
        self.assertIsNone(s._cap('x' * 7000))
        c.revise_token_cap = True
        self.assertEqual(s._cap('x' * 7000), min(c.synthesizer.max_tokens, int(7000 / 3.5 * 1.6) + 800))


class TestLaneTimeline(unittest.TestCase):
    def test_segments_and_distance(self):
        T = [[['ego', 0.0, 50.0, 0.0, 0.0], ['runner', 0.5 * i, 0.0, 1.0, 0.0]] for i in range(60)]
        rows = [[i, 'Sidewalk' if i < 30 else ('' if i == 30 else 'Driving'), 5, -2, 'road'] for i in range(0, 60, 5)]
        L = {'tracks': T, 'sim_dt': .1, 'trigger_frame': 0, 'road_probe': {'every': 5, 'roles': {'runner': rows}}}
        tl = evidence.lane_timeline(L)['runner']
        self.assertTrue(tl.startswith('Sidewalk 0.0-2.5 s (0-12 m travelled)'), tl)
        self.assertIn('Driving 3.5-5.5 s', tl)
        self.assertNotIn('off-map', tl)                    # a one-sample seam blip is dropped


class TestDropChecks(unittest.TestCase):
    def run_obj(self):
        c = Config()
        c.feedback_can_drop_checks = True
        r = Run.__new__(Run)
        r.spec, r.cfg = SPEC, c
        return r

    def idea(self):
        return {'checks': [{'metric': 'sidewalk_share', 'role': 'cyclist', 'op': '>=', 'value': .8, 'variant': 'anomaly'},
                           {'metric': 'starts_on_sidewalk', 'role': 'cyclist', 'op': '==', 'value': 0,
                            'variant': 'anomaly'}]}

    def test_drops_failing_contradicting_check(self):
        idea = self.idea()
        wrong = [{'metric': 'starts_on_sidewalk', 'role': 'cyclist', 'variant': 'anomaly',
                  'contradicts': 'A cyclist rides a bicycle on the sidewalk, not on the road'}]
        checks = [chk('sidewalk_share', True, '>=', .8), chk('starts_on_sidewalk', False, '==', 0)]
        d = self.run_obj().drop_checks(idea, wrong, checks)
        self.assertEqual([x['metric'] for x in d], ['starts_on_sidewalk'])
        self.assertEqual([x['metric'] for x in idea['checks']], ['sidewalk_share'])

    def test_labelled_quote_and_useless_relax_still_drops(self):
        r = self.run_obj()
        r.cfg.relax_invented_thresholds = True
        idea = self.idea()
        wrong = [{'metric': 'starts_on_sidewalk', 'role': 'cyclist', 'variant': 'anomaly', 'relax_to': 0,
                  'contradicts': 'A1. A cyclist rides a bicycle on the sidewalk, not on the road'}]
        checks = [chk('sidewalk_share', True, '>=', .8), chk('starts_on_sidewalk', False, '==', 0)]
        self.assertEqual([x['metric'] for x in r.drop_checks(idea, wrong, checks)], ['starts_on_sidewalk'])

    def test_refuses_invented_quote_passing_check_and_last_check(self):
        r = self.run_obj()
        idea = self.idea()
        bad_quote = [{'metric': 'starts_on_sidewalk', 'role': 'cyclist', 'contradicts': 'the cyclist may start anywhere'}]
        checks = [chk('sidewalk_share', True, '>=', .8), chk('starts_on_sidewalk', False, '==', 0)]
        self.assertEqual(r.drop_checks(idea, bad_quote, checks), [])
        passing = [{'metric': 'sidewalk_share', 'role': 'cyclist',
                    'contradicts': 'The cyclist covers at least fifteen metres on the sidewalk.'}]
        self.assertEqual(r.drop_checks(idea, passing, checks), [])          # only FAILING checks can go
        only = {'checks': [self.idea()['checks'][1]]}
        wrong = [{'metric': 'starts_on_sidewalk', 'contradicts': 'A cyclist rides a bicycle on the sidewalk'}]
        self.assertEqual(r.drop_checks(only, wrong, checks), [])            # never the last anomaly check


class TestFeedbackPrompt(unittest.TestCase):
    def test_schema_switch(self):
        c = Config()
        c.use_fewshot = False
        llm = ScriptedLLM({'feedback': json.dumps({'route': 'code', 'diagnosis': 'd', 'instructions': ['x']})})
        FeedbackAgent(llm, c).advise(SPEC, {'checks': []}, 'code', {'verdict': 'fail'}, {})
        self.assertNotIn('wrong_checks', json.dumps(llm.log[-1][1]))
        c.feedback_can_drop_checks = c.lane_timeline = True
        FeedbackAgent(llm, c).advise(SPEC, {'checks': []}, 'code', {'verdict': 'fail'}, {})
        sent = json.dumps(llm.log[-1][1])
        self.assertIn('wrong_checks', sent)
        self.assertIn('lane_timeline', sent)


class TestTwinOnly(unittest.TestCase):
    def test_two_calls_and_prior_kept(self):
        c = Config()
        llm = ScriptedLLM({'describe': json.dumps({'images': [{'id': 1, 'where': 'road', 'doing': 'riding'}]}),
                           'twin': json.dumps({'nominal_clean': True, 'reason': 'on the road'})})
        prior = {'verdict': 'pass', 'scores': {'rule_compliance': 5}, 'mean_score': 4.5}
        with tempfile.TemporaryDirectory() as d:
            img = Path(d) / 'f.jpg'
            img.write_bytes(b'\xff\xd8\xff\xd9')
            out = Auditor(llm, c).twin_only(SPEC, {'anomaly_story': 'rides on the sidewalk'}, prior,
                                            [{'caption': 'c', 'neutral': 'n', 'path': str(img)}],
                                            [chk('sidewalk_share', True, '<=', .2, 'nominal')])
        self.assertEqual(llm.calls, 2)
        self.assertTrue(out['nominal_clean'])
        self.assertEqual(out['mean_score'], 4.5)
        self.assertEqual(out['verdict'], 'pass')


if __name__ == '__main__':
    unittest.main()


class TestCodecheckSetA(unittest.TestCase):
    BASE = '''import carla
import kit
class S(kit.Scene):
    def setup(self):
        s = self.site
        self.people = []
        for k in range(3):
            p = kit.spawn_walker(self.ctx, 'walker.pedestrian.0001', s.at(k, -1), 0)
            self.people.append(p)
        self.car = kit.spawn_prop(self.ctx, 'static.prop.bin', s.at(0, -1))
        TRACKED
    def update(self, i, t):
        s = self.site
        for p in self.people:
            loc = p.get_location()
            WALK
'''

    def errs(self, tracked, walk, **kw):
        from agentic import codecheck
        src = self.BASE.replace('TRACKED', tracked).replace('WALK', walk)
        return [e for e in codecheck.check(src, **kw) if 'tracked' in e or 'walk(' in e]

    def test_flags_off_by_default(self):
        self.assertEqual(self.errs("self.tracked = [('a', self.people[0])]", 'kit.walk(p, s.at(1, 2), 1.0)'), [])

    def test_partial_and_missing_tracking(self):
        e = self.errs("self.tracked = [('a', self.people[0])]", 'kit.walk(p, s.to_road_at(loc), 1.0)', track_all=True)
        self.assertEqual(len(e), 2, e)                               # people partial, car missing
        ok = self.errs("self.tracked = [(f'p{k}', a) for k, a in enumerate(self.people)] + [('bin', self.car)]",
                       'kit.walk(p, s.to_road_at(loc), 1.0)', track_all=True)
        self.assertEqual(ok, [])
        comp = self.errs("self.tracked = [(f'p{i}', self.people[i]) for i in range(3)] + [('bin', self.car)]",
                         'kit.walk(p, s.to_road_at(loc), 1.0)', track_all=True)
        self.assertEqual(comp, [])                                   # v6 riot_crowd false positive
        explicit = self.errs("self.tracked = [('a', self.people[0]), ('b', self.people[1]), ('c', self.people[2]), "
                             "('bin', self.car)]", 'kit.walk(p, s.to_road_at(loc), 1.0)', track_all=True)
        self.assertEqual(explicit, [])                               # v7 crowd_panic false positive

    def test_walk_with_location(self):
        tr = "self.tracked = [(f'p{k}', a) for k, a in enumerate(self.people)] + [('bin', self.car)]"
        self.assertEqual(len(self.errs(tr, 'target = s.at(1, 2)\n            kit.walk(p, target, 1.0)', carla_types=True)), 1)
        self.assertEqual(len(self.errs(tr, 'kit.walk(p, s.at(1, 2), 1.0)', carla_types=True)), 1)
        self.assertEqual(self.errs(tr, 'kit.walk(p, s.to_road_at(loc), 1.0)', carla_types=True), [])


class TestSpeedFromPositions(unittest.TestCase):
    def test_kinematic_prop(self):
        T = [[['ego', 0.0, 50.0, 0.0, 0.0], ['box', 0.0 if i < 20 else 0.3 * (i - 20), 0.0, 1.0, 0.0]] for i in range(60)]
        L = {'tracks': T, 'sim_dt': .1, 'trigger_frame': 0}
        chk = {'metric': 'max_speed', 'role': 'box', 'op': '>=', 'value': 2.0}
        try:
            evidence.SPEED_FROM_POSITIONS = False
            self.assertFalse(evidence.eval_check(L, chk, 'cctv')[0])
            evidence.SPEED_FROM_POSITIONS = True
            ok, x, _ = evidence.eval_check(L, chk, 'cctv')
            self.assertTrue(ok, x)
            self.assertAlmostEqual(x, 3.0, places=1)
        finally:
            evidence.SPEED_FROM_POSITIONS = False


class TestCheckHistory(unittest.TestCase):
    def test_unchanged_marked(self):
        from agentic.orchestrator import check_history
        h = check_history([(0, {'max_drop_m(victim)': '0.68, need >= 0.7 FAIL', 'x': '1 PASS'}),
                           (1, {'max_drop_m(victim)': '0.68, need >= 0.7 FAIL', 'x': '2 PASS'})])
        self.assertIn('UNCHANGED', h['max_drop_m(victim)'])
        self.assertNotIn('UNCHANGED', h['x'])


class TestRelaxCheck(unittest.TestCase):
    REQ = 'A cyclist rides a bicycle on the sidewalk, not on the road. The cyclist covers at least fifteen metres.'

    def idea(self):
        return {'checks': [{'metric': 'sidewalk_share', 'role': 'cyclist', 'op': '>=', 'value': .8, 'variant': 'anomaly'},
                           {'metric': 'max_along_m', 'role': 'cyclist', 'op': '>=', 'value': 15, 'variant': 'anomaly'}]}

    def ev(self, metric, op, value, measured):
        return {'check': {'metric': metric, 'op': op, 'value': value, 'variant': 'anomaly'}, 'ok': False,
                'measured': measured}

    def test_relaxes_invented_threshold(self):
        from agentic.orchestrator import relax_check
        idea = self.idea()
        r = relax_check(idea, {'metric': 'sidewalk_share', 'role': 'cyclist', 'relax_to': .75},
                        [self.ev('sidewalk_share', '>=', .8, .79)], self.REQ.lower())
        self.assertEqual(r['relaxed_from'], .8)
        self.assertEqual(idea['checks'][0]['value'], .75)

    def test_refuses_request_number_too_loose_or_not_passing(self):
        from agentic.orchestrator import relax_check
        req = self.REQ.lower()
        self.assertIsNone(relax_check(self.idea(), {'metric': 'max_along_m', 'relax_to': 12},
                                      [self.ev('max_along_m', '>=', 15, 13)], req))          # 'fifteen' is in the request
        self.assertIsNone(relax_check(self.idea(), {'metric': 'sidewalk_share', 'relax_to': .4},
                                      [self.ev('sidewalk_share', '>=', .8, .45)], req))      # more than 30% looser
        self.assertIsNone(relax_check(self.idea(), {'metric': 'sidewalk_share', 'relax_to': .78},
                                      [self.ev('sidewalk_share', '>=', .8, .7)], req))       # still fails


class TestGroundedChecks(unittest.TestCase):
    def test_grounded(self):
        from agentic.agents import grounded
        ok = {'metric': 'sidewalk_share', 'variant': 'anomaly', 'because': 'rides a bicycle on the sidewalk'}
        bad = {'metric': 'stopped_in_driving_lane_s', 'variant': 'anomaly', 'because': 'stops in the driving lane'}
        wrong_variant = {'metric': 'x', 'variant': 'nominal', 'because': 'rides a bicycle on the sidewalk'}
        nominal = {'metric': 'x', 'variant': 'nominal', 'because': 'The cyclist rides the same route on the road'}
        self.assertTrue(grounded(ok, SPEC))
        self.assertFalse(grounded(bad, SPEC))
        self.assertFalse(grounded(wrong_variant, SPEC))
        self.assertTrue(grounded(nominal, SPEC))
        self.assertFalse(grounded({'metric': 'x', 'because': 'sidewalk'}, SPEC))      # too short to be a quote


class TestCreatorSalvageAndQuotes(unittest.TestCase):
    def test_label_and_ellipsis_quotes(self):
        from agentic.agents import grounded
        self.assertTrue(grounded({'variant': 'anomaly', 'because': 'A1. A cyclist rides a bicycle on the sidewalk'}, SPEC))
        self.assertTrue(grounded({'variant': 'anomaly', 'because': 'The cyclist covers... fifteen metres on the sidewalk'},
                                 SPEC))
        self.assertFalse(grounded({'variant': 'anomaly', 'because': 'A1. The cyclist stops in the lane'}, SPEC))

    def test_salvage_ideas(self):
        from agentic.agents import salvage_ideas
        broken = ('```json\n{"ideas": [ {"name": "a", "actors": [{"role": "r", "kind": "adult"}], "note": "x } ] y"},\n'
                  '  "best": 0 } ]\n```')
        out = salvage_ideas(broken)
        self.assertEqual([i['name'] for i in out['ideas']], ['a'])


class TestCodecheckV7(unittest.TestCase):
    SRC = '''import carla
import kit
class S(kit.Scene):
    def setup(self):
        s = self.site
        a = 3 - s.s_mid[0]
        self.bike = self.ctx.world.try_spawn_actor(None, None)
        self.idle = kit.Idler(self.ctx, self.bike, 0, 0, 1)
        self.tracked = [('bike', self.bike)]
    def update(self, i, t):
        self.go(self.bike, -1, 0, 3.0)
'''

    def test_rules(self):
        from agentic import codecheck
        e = codecheck.check(self.SRC, carla_types=True)
        self.assertTrue(any('s_mid is a number' in x for x in e))
        self.assertTrue(any('Idler is for walkers' in x for x in e))
        self.assertTrue(any('go() is for walkers' in x for x in e))
        self.assertFalse([x for x in codecheck.check(self.SRC) if 'walkers' in x or 'number (metres)' in x])


class TestContactFrame(unittest.TestCase):
    def test_only_in_view_contact_added_props_ignored(self):
        T = []
        for i in range(100):
            T.append([['ego', 0.0, -30.0, 0.0, 0.0], ['thief', 10.0 - 0.1 * i, 0.0, 1.0, 0.0], ['victim', 0.0, 0.5, 1.0, 0.0],
                      ['bag', 10.0 - 0.1 * i, 0.3, 1.0, 0.0]])
        L = {'tracks': T, 'sim_dt': .1, 'trigger_frame': 0, 'anomaly_start_frame': 10, 'anomaly_end_frame': 99,
             'actor_types': {'bag': 'static.prop.shoppingbag', 'thief': 'walker.pedestrian.0001',
                             'victim': 'walker.pedestrian.0002'}}
        d, f, r = evidence.contact_frame(L, 'thief', 10, 99, with_dist=True)
        self.assertEqual((f, r), (99, 'victim'))                         # the carried bag is ignored
