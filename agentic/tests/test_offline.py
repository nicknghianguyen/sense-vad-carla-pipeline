"""Offline tests (no CARLA, no LLM server): python3 -m unittest discover -s agentic/tests -t .

- every existing kit scene passes the static checker (the checker doesn't reject real, working scenes)
- the checker catches the typical hallucinations
- JSON / code extraction from chatty answers
- the whole loop with a scripted LLM and a fake renderer (real labels.json + a test-pattern mp4):
  creator -> synth (static repair) -> render -> audit fail -> feedback -> revise -> audit pass -> nominal -> accept
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from agentic import codecheck, evidence, knowledge as K
from agentic.config import Config, SCENES
from agentic.llm import ScriptedLLM, extract_json, extract_python
from agentic.orchestrator import Run
from agentic.render import RenderResult, classify
from agentic.spec import Spec

# older scenes that draw from self.rng in setup()/update() (safe there by ordering; the rule is strict for new code)
LEGACY_RNG = {'bike_collision', 'crowd_chaos', 'police_chase', 'vehicle_pedestrian_collision'}


def template_as(name, inject=''):
    src = (SCENES / 'scene_template.py').read_text()
    src = src.replace("NAME = CATEGORY = 'scene_template'", f"NAME = CATEGORY = '{name}'")
    if inject:
        src = src.replace('        s = self.site\n', f'        s = self.site\n        {inject}\n', 1)
    return src


class TestStatic(unittest.TestCase):
    def test_existing_scenes_pass(self):
        for name in K.kit_scenes():
            errs = codecheck.check((SCENES / f'{name}.py').read_text())
            if name in LEGACY_RNG:
                errs = [e for e in errs if 'self.rng used' not in e]
            self.assertEqual(errs, [], name)

    def test_catches_hallucinations(self):
        errs = codecheck.check(template_as('x', 'kit.spawn_person(self.ctx)'), 'x')
        self.assertTrue(any('kit.spawn_person does not exist' in e for e in errs), errs)
        errs = codecheck.check(template_as('x').replace('import carla', 'import carla\nimport os'), 'x')
        self.assertTrue(any('import os' in e for e in errs))
        errs = codecheck.check(template_as('x', 'self.q = self.rng.random()'), 'x')
        self.assertTrue(any('self.rng used in setup' in e for e in errs))
        self.assertTrue(codecheck.check(template_as('x'), 'y'))           # wrong NAME

    def test_api_reference_present(self):
        ref = K.api_reference()
        for h in ('## 4.', '## 6.', '## 7.', '## 13.'):
            self.assertIn(h, ref)


class TestParsing(unittest.TestCase):
    def test_json(self):
        self.assertEqual(extract_json('<think>{"no": 1}</think> Sure!\n```json\n{"a": {"b": "}"}}\n```'),
                         {'a': {'b': '}'}})
        self.assertEqual(extract_json('text {"a": "x\\"y"} more'), {'a': 'x"y'})

    def test_python(self):
        self.assertEqual(extract_python('hi\n```python\nprint(1)\n```\nbye'), 'print(1)\n')

    def test_classify(self):
        self.assertEqual(classify(1, 'Traceback (most recent call last):\n  x\nAttributeError: foo'), 'code')
        self.assertEqual(classify(1, 'Traceback (most recent call last):\nRuntimeError: time-out of 60000ms'),
                         'infra')
        self.assertEqual(classify(0, ''), '')
        self.assertEqual(classify(2, "python: can't open file 'x.py': [Errno 2] No such file or directory"), 'infra')


def fake_clip(clip, variant, n=300, start=100):
    """labels.json like kit.run writes (tracks [role, x, y, z, speed]) + 1-camera test videos."""
    clip.mkdir(parents=True, exist_ok=True)
    tracks = [[['ego', 2.0 * i * 0.039, 0.0, 0.0, 2.0], ['loiterer', 30.0, 2.5, 0.0, 0.5],
               ['passerby', 40.0 - 0.05 * i, 3.0, 0.0, 1.2]] for i in range(n)]
    eye = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    cam = {'K': [[640, 0, 640], [0, 640, 360], [0, 0, 1]], 'world_to_camera': eye, 'width': 1280, 'height': 720,
           'fov': 90.0}
    s = start if variant == 'anomaly' else None
    L = {'fps': 20, 'sim_dt': 0.039, 'site': 'town02_road7', 'weather': 'ClearNoon', 'total_frames': n,
         'anomaly_start_frame': s, 'anomaly_end_frame': (n - 1) if s is not None else None,
         'frame_labels': [int(s is not None and i >= s) for i in range(n)], 'tracks': tracks,
         'cameras': {'ego': cam, 'cctv': cam}}
    (clip / 'labels.json').write_text(json.dumps(L))
    for v in ('ego', 'cctv'):
        (clip / v).mkdir(exist_ok=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=1280x720:rate=20',
                        '-frames:v', str(n), '-pix_fmt', 'yuv420p', str(clip / v / 'video.mp4')], check=True)


class FakeRenderer:
    """Stands in for agentic.render: first anomaly render crashes (exercises the crash repair), then succeeds."""

    def __init__(self):
        self.calls = []

    def render(self, cfg, script, seed, variant, view, out_root, extra_args=(), log_dir=None):
        self.calls.append((variant, Path(script).read_text()))
        if len(self.calls) == 1:
            return RenderResult(ok=False, kind='code', error='Traceback...\nAttributeError: boom', seconds=1.0)
        clip = Path(out_root) / codecheck.scene_name(Path(script).read_text()) / f'{variant}_{seed:03d}'
        fake_clip(clip, variant)
        return RenderResult(ok=True, clip_dir=clip, seconds=2.0)

    def trim(self, cfg, out_root, frames=None):
        return True

    def server_alive(self, cfg):
        return True


IDEA = {'name': 'loitering_car', 'anomaly_story': 'a person paces next to a parked car',
        'nominal_story': 'the person walks past', 'main_role': 'loiterer',
        'actors': [{'role': 'loiterer', 'kind': 'adult'}, {'role': 'passerby', 'kind': 'adult'}],
        'closest_existing_scene': 'scene_template',
        'checks': [{'metric': 'max_along_m', 'role': 'loiterer', 'op': '<=', 'value': 3.0, 'variant': 'anomaly'},
                   {'metric': 'visible_s', 'role': 'loiterer', 'op': '>', 'value': 3.0, 'variant': 'anomaly'},
                   {'metric': 'max_speed', 'role': 'loiterer', 'op': '<', 'value': 2.0, 'variant': 'nominal'}]}
DESCRIBE = json.dumps({'images': [{'id': k + 1, 'where': 'sidewalk', 'doing': 'pacing'} for k in range(40)]})
AUDIT = lambda verdict, s: json.dumps({'frame_notes': ['ok'], 'scores': {k: s for k in (
    'rule_compliance', 'anomaly_visible', 'realism', 'label_alignment')}, 'issues': [], 'verdict': verdict,
    'nominal_clean': True, 'summary': verdict})


@unittest.skipUnless(shutil.which('ffmpeg'), 'needs ffmpeg')
class TestLoop(unittest.TestCase):
    def test_full_loop(self):
        good = template_as('loitering_car')
        bad = template_as('loitering_car', 'kit.spawn_person(self.ctx)')
        llm = ScriptedLLM({
            'creator': 'Here you go:\n```json\n' + json.dumps({'ideas': [IDEA], 'best': 0}) + '\n```',
            'synth': f'```python\n{bad}```',
            'repair_static': f'```python\n{good}```',
            'repair_code': f'```python\n{good}```',
            'describe': DESCRIBE,
            'twin': json.dumps({'nominal_clean': True, 'reason': 'stays on the sidewalk'}),
            'audit': [AUDIT('fail', 2), AUDIT('pass', 4), AUDIT('pass', 4)],
            'feedback': json.dumps({'route': 'code', 'diagnosis': 'pacing too short',
                                    'instructions': ['randomize(): draw 3-4 stops instead of 2-3']}),
            'revise': f'```python\n{good}```',
        })
        spec = Spec(title='loitering test', anomaly_rules=['a person paces'], camera='ego')
        cfg = Config(frames_per_clip=4, nominal_frames=2)
        with tempfile.TemporaryDirectory() as td:
            fr = FakeRenderer()
            res = Run(spec, cfg, llm, out_dir=td, renderer=fr, log=lambda *_: None).run()
            self.assertTrue(res['accepted'], res)
            self.assertEqual(res['round'], 1)
            st = res['stats']
            self.assertEqual((st['static_repairs'], st['crash_repairs'], st['audits']), (1, 1, 3))
            self.assertEqual([c[0] for c in fr.calls], ['anomaly', 'anomaly', 'anomaly', 'nominal'])
            acc = Path(td) / 'accepted'
            self.assertTrue((acc / 'loitering_car.py').exists())
            self.assertTrue((acc / 'loitering_car' / 'nominal_000' / 'labels.json').exists())
            # blind stage: images (full + zoom) with neutral captions, no story
            desc_msg = [m for t, m in llm.log if t.startswith('describe')][0][1]['content']
            self.assertGreaterEqual(sum(p['type'] == 'image_url' for p in desc_msg), 8)
            self.assertFalse(any('pace' in p.get('text', '') or 'anomaly' in p.get('text', '') for p in desc_msg))
            self.assertTrue(any('zoom' in p.get('text', '') for p in desc_msg))
            # judge stage: the observer's notes + captions with visibility + check results
            judge = [m for t, m in llm.log if t.startswith('audit')][0][1]['content']
            self.assertIn('loiterer in view', judge)
            self.assertIn('PASS: max_along_m(loiterer)', judge)
            ev = [json.loads(x)['event'] for x in (Path(td) / 'events.jsonl').read_text().splitlines()]
            self.assertEqual(ev[-1], 'accepted')

    def test_creator_rejects_bad_checks(self):
        from agentic.agents import SceneCreator
        bad = dict(IDEA, checks=[{'metric': 'crossed_street', 'role': 'loiterer', 'op': '>=', 'value': 1}])
        llm = ScriptedLLM({'creator': [json.dumps({'ideas': [bad]}), json.dumps({'ideas': [IDEA]})]})
        ideas = SceneCreator(llm, Config()).propose(Spec(title='t', anomaly_rules=['x']))
        self.assertEqual(llm.calls, 2)                               # re-asked, not silently dropped
        self.assertEqual(len(ideas[0]['checks']), 3)
        self.assertIn('unknown metric', llm.log[1][1][-1]['content'])

    def test_failed_check_rejects(self):
        good = template_as('loitering_car')
        idea = dict(IDEA, checks=[{'metric': 'max_across_m', 'role': 'loiterer', 'op': '>=', 'value': 6.0},
                                  {'metric': 'max_speed', 'role': 'loiterer', 'op': '<', 'value': 2.0, 'variant': 'nominal'}])
        llm = ScriptedLLM({'creator': json.dumps({'ideas': [idea]}), 'synth': f'```python\n{good}```',
                           'repair_code': f'```python\n{good}```', 'describe': DESCRIBE,
                           'audit': AUDIT('pass', 5)})               # the VLM says pass, the tracks say no
        cfg = Config(frames_per_clip=3, max_iterations=1, audit_when_gates_fail=True, max_ideas=1)
        with tempfile.TemporaryDirectory() as td:
            res = Run(Spec(title='t', anomaly_rules=['x'], camera='cctv'), cfg, llm, out_dir=td,
                      renderer=FakeRenderer(), log=lambda *_: None).run()
            self.assertFalse(res['accepted'])
            a = json.loads((Path(td) / 'idea_0' / 'round_0' / 'audit.json').read_text())
            self.assertEqual(a['verdict'], 'fail')

    def test_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            fake_clip(Path(td) / 'c', 'anomaly')
            L = evidence.load_labels(Path(td) / 'c')
            m = evidence.metrics(L, 'loiterer', ['ego', 'cctv'])
            self.assertGreater(m['ego']['visible_s'], 3.0)
            self.assertEqual(m['cctv']['visible_share'], 1.0)
            fr = evidence.sample_frames(L, 'loiterer', 'ego', 5)
            self.assertIn(L['anomaly_start_frame'] - 51, fr)          # ~2 s context frame
            shots = evidence.extract(Path(td) / 'c' / 'ego' / 'video.mp4', fr, Path(td) / 'f', 160)
            self.assertEqual(len(shots), len(fr))


if __name__ == '__main__':
    unittest.main()


class TestFewShot(unittest.TestCase):
    def test_snippet_apis_exist(self):
        """Every kit.* / su.* / site (s.*) name used in a snippet exists: the examples must not teach invented APIs."""
        import re
        kit_names, su_names = K.module_names('kit'), K.module_names('scene_utils')
        site = K.class_members('kit', 'SidewalkSite', 'MirroredSite', 'ShiftedSite')
        for p in sorted((K.FEWSHOT / 'snippets').glob('*.md')):
            code = p.read_text().split('```python', 1)[1]
            for mod, name in re.findall(r'\b(kit|su|s)\.(\w+)', code):
                ok = {'kit': kit_names, 'su': su_names, 's': site}[mod]
                self.assertIn(name, ok, f'{p.name}: {mod}.{name}')

    def test_selection_and_holdout(self):
        names = [n for n, _, _ in K.snippets('a pedestrian crosses the road')]
        self.assertIn('cross_road', names)
        self.assertIn('stop_at_block_end', names)                    # always-on, never cut by the cap
        self.assertNotIn('cross_road', [n for n, _, _ in K.snippets('crosses the road', holdout=['cross_road'])])
        self.assertNotIn('carry_and_put_down_prop', [n for n, _, _ in K.snippets('he leaves the sidewalk')])
        self.assertEqual(K.feedback_examples(['jaywalking']), [])

    def test_verify_scene_passes_checker(self):
        src = (K.FEWSHOT / 'verify' / 'snippet_cross_check.py').read_text()
        self.assertEqual(codecheck.check(src, 'snippet_cross_check'), [])

    def test_prompts_carry_examples(self):
        from agentic.agents import SceneSynthesizer
        idea = dict(IDEA, anomaly_story='a pedestrian crosses the road mid-block')
        spec = Spec(title='t', anomaly_rules=['x'])
        on = SceneSynthesizer(None, Config())._base(spec, idea)[-1]['content']
        off = SceneSynthesizer(None, Config(use_fewshot=False))._base(spec, idea)[-1]['content']
        self.assertIn('Verified patterns', on)
        self.assertNotIn('Verified patterns', off)

    def test_idea_examples_valid_and_verified(self):
        """Creator examples pass the creator's own validation and every check passed on a render (except recorded
        known defects)."""
        from agentic.agents import SceneCreator
        ex = K.idea_examples()
        self.assertGreaterEqual(len(ex), 3)
        llm = ScriptedLLM({'creator': json.dumps({'ideas': ex})})
        self.assertEqual(len(SceneCreator(llm, Config()).propose(Spec(title='t', anomaly_rules=['x']))), len(ex))
        self.assertEqual(llm.calls, 1)                              # accepted first time
        self.assertNotIn('verified', json.dumps(ex))                # stripped from the prompt
        for p in (K.FEWSHOT / 'ideas').glob('*.json'):
            res = json.loads(p.read_text())['verified']['results']
            self.assertGreaterEqual(sum(r['ok'] for r in res) / len(res), 0.8, p.name)
        self.assertEqual(len(K.idea_examples(['street_crossing'])), len(ex) - 1)

