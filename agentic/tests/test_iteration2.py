import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from agentic import codecheck, evidence
from agentic.config import Config, REPO
from agentic.motion_checks import evaluate
from agentic.orchestrator import Run
from agentic.render import RenderResult
from agentic.spec import Spec
from agentic.tests.test_offline import IDEA, template_as


def labels(positions, lanes=None, dt=.1):
    n = len(positions)
    return {'sim_dt':dt, 'trigger_frame':0,
            'tracks':[[['ego',-20+i*.1,0,0,1],['target',x,y,0,0]] for i,(x,y) in enumerate(positions)],
            'road_probe':{'every':1,'roles':{'target':[[i,(lanes or ['Driving']*n)[i],1,-1,'road'] for i in range(n)],
                                          'ego':[[i,'Driving',1,-1,'road'] for i in range(n)]}}}


class TestMotionContracts(unittest.TestCase):
    def test_continuous_stop_after_moving_despite_zero_reported_velocity(self):
        L = labels([(i*.3,0) for i in range(31)]+[(9,0)]*40)
        self.assertGreaterEqual(evaluate(L,'target','stop_after_motion_s')[0],4)
        self.assertGreaterEqual(evaluate(L,'target','stopped_in_driving_lane_s')[0],4)
        self.assertAlmostEqual(evaluate(L,'target','xy_max_speed')[0],3)
        self.assertLess(evaluate(L,'target','braking_time_s')[0],.3)
        self.assertEqual(evaluate(L,'target','ahead_same_lane_at_trigger')[0],1)

    def test_frozen_actor_and_disjoint_pauses_do_not_satisfy_duration(self):
        self.assertEqual(evaluate(labels([(3,1)]*100),'target','stop_after_motion_s')[0],0)
        p=[(i*.3,0) for i in range(21)]+[(6,0)]*20+[(6+i*.3,0) for i in range(1,11)]+[(9,0)]*20
        self.assertLess(evaluate(labels(p),'target','stop_after_motion_s')[0],3)

    def test_lane_and_missing_trajectory_fail_closed(self):
        p=[(i*.3,0) for i in range(31)]+[(9,0)]*40
        L=labels(p,['Sidewalk']*len(p))
        self.assertEqual(evaluate(L,'target','stopped_in_driving_lane_s')[0],0)
        del L['road_probe']
        self.assertIsNone(evaluate(L,'target','stopped_in_driving_lane_s')[0])
        L=labels(p)
        for row in L['tracks'][45:50]:row.pop()
        self.assertLess(evaluate(L,'target','stop_after_motion_s')[0],3)

    def test_weaving_rejects_noise_and_accepts_repeated_excursions(self):
        L=labels([(i*.2,math.sin(i*.2)) for i in range(100)])
        self.assertGreaterEqual(evaluate(L,'target','lateral_reversals')[0],4)
        self.assertGreater(evaluate(L,'target','lateral_span_m')[0],1.9)
        self.assertGreater(evaluate(L,'target','forward_progress_m')[0],10)
        L=labels([(i*.2,.05*math.sin(i)) for i in range(100)])
        self.assertEqual(evaluate(L,'target','lateral_reversals')[0],0)

    def test_wrong_actor_type_cannot_pass_by_role_name(self):
        L=labels([(i*.2,0) for i in range(20)]); L['actor_types']={'target':'vehicle.audi.a2'}
        self.assertEqual(evaluate(L,'target','is_bicycle')[0],0)
        L['actor_types']['target']='vehicle.diamondback.century'
        self.assertEqual(evaluate(L,'target','is_bicycle')[0],1)

    def test_original_false_pass_is_rejected(self):
        clip=REPO/'runs/comparison_3cases_20261214/pedestrian_cross_stop/ours/idea_0/round_0/out/pedestrian_road_stop/anomaly_000'
        if not clip.exists():self.skipTest('original pilot artifact not installed')
        L=evidence.load_labels(clip)
        self.assertAlmostEqual(evaluate(L,'pedestrian','stop_after_motion_s')[0],.156)
        self.assertEqual(evaluate(L,'pedestrian','stopped_in_driving_lane_s')[0],0)


class TestIteration2Acceptance(unittest.TestCase):
    def test_known_api_hallucinations_rejected_before_render(self):
        for injection, part in [('x = self.site.axis_at(self.site.at(0,0)).rotation','Vector3D'),
                                ('x = carla.BlueprintLibrary.Blueprint','ActorBlueprint')]:
            self.assertTrue(any(part in e for e in codecheck.check(template_as('test_scene',injection))))

    def test_final_audit_failure_cannot_be_accepted(self):
        cfg=Config(max_iterations=1,max_ideas=1)
        with tempfile.TemporaryDirectory() as td:
            run=Run(Spec(title='test',anomaly_rules=['x'],camera='cctv'),cfg,Mock(calls=0),td,log=lambda *_:None)
            run.creator.propose=Mock(return_value=[copy.deepcopy(IDEA)])
            run.synth.write=Mock(return_value=template_as('loitering_car'))
            run.render_ok=Mock(return_value=('',RenderResult(ok=True,clip_dir=Path(td))))
            run.collect=Mock(return_value=({'anomaly_start_frame':None},
                {'anomaly_start_frame':1,'cctv':{'visible_s':10}},[],[]))
            run.audit=Mock(side_effect=[{'verdict':'pass','mean_score':5,'issues':[]},
                                       {'verdict':'fail','mean_score':1,'nominal_clean':True,'issues':[]}])
            run.accept=Mock(side_effect=AssertionError('failed final audit was accepted'))
            self.assertFalse(run.run()['accepted'])

    def test_required_checks_are_independent_of_creator_checks(self):
        cfg=Config(required_checks=[{'metric':'stop_after_motion_s','role':'$main','op':'>=','value':3}])
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            run=Run(Spec(title='test',anomaly_rules=['x'],camera='cctv'),cfg,Mock(),td,log=lambda *_:None)
            run.renderer_extract=Mock(return_value=[])
            L=labels([(i*.2,0) for i in range(40)])
            with patch('agentic.evidence.load_labels',return_value=L):
                _,_,_,checks=run.collect({'main_role':'target','checks':[]},Path(td),Path(td),'anomaly')
            self.assertEqual(len(checks),1)
            self.assertFalse(checks[0]['ok'])


if __name__=='__main__':unittest.main()
