"""The loop: spec -> ideas -> code -> (static check / repair) -> render anomaly -> evidence -> audit -> feedback ->
revise ... -> render the nominal twin -> final audit -> accept.

Everything is written under runs/<stamp>_<title>/ so a run can be inspected and its statistics reproduced:
  spec.json, config.json, llm_trace.jsonl (every prompt + answer), events.jsonl (one line per step),
  idea_<k>/round_<j>/{scene.py, static_check.json, render logs, out/, frames/, metrics.json, audit.json,
  feedback.json}, accepted/<name>.py + clips, summary.json
"""
import json
import shutil
import time
from pathlib import Path

from . import codecheck, evidence, knowledge as K, render as R
from .agents import Auditor, FeedbackAgent, SceneCreator, SceneSynthesizer
from .config import REPO
from .llm import LLMError


def gate_category(message):
    if message.startswith('no anomaly frames'):
        return 'labels'
    if 'camera:' in message or 'visible_s' in message:
        return 'visibility'
    if any(k in message for k in ('is_bicycle', 'is_passenger_car')):
        return 'actor_type'
    if any(k in message for k in ('lane', 'sidewalk', 'in_road')):
        return 'placement'
    if any(k in message for k in ('_s(', 'braking_time', 'stop_after')):
        return 'timing'
    return 'behavior'


class Run:
    def __init__(self, spec, cfg, llm, out_dir=None, renderer=None, audit_llm=None, log=print):
        self.spec, self.cfg, self.log = spec, cfg, log
        evidence.CCTV_MAX_DIST = getattr(cfg, 'cctv_max_dist_m', 60.0)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        slug = ''.join(c if c.isalnum() else '_' for c in spec.title.lower())[:40].strip('_')
        self.dir = (Path(out_dir) if out_dir else REPO / 'runs' / f'{stamp}_{slug}').resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.creator, self.synth = SceneCreator(llm, cfg), SceneSynthesizer(llm, cfg)
        self.auditor, self.feedback = Auditor(audit_llm or llm, cfg), FeedbackAgent(llm, cfg)
        self.renderer = renderer or R
        self.stats = {'llm_calls': 0, 'static_repairs': 0, 'crash_repairs': 0, 'renders': 0, 'render_s': 0.0,
                      'infra_failures': 0, 'rounds': 0, 'concept_resets': 0, 'audits': 0}
        self.llm = llm
        (self.dir / 'spec.json').write_text(json.dumps(spec.__dict__, indent=1))
        (self.dir / 'config.json').write_text(json.dumps(cfg.to_json(), indent=1))

    # ── bookkeeping ──
    def event(self, what, **kw):
        rec = {'t': round(time.time(), 1), 'event': what, **kw}
        with open(self.dir / 'events.jsonl', 'a') as f:
            f.write(json.dumps(rec, default=str) + '\n')
        self.log(f'[{what}] ' + ' '.join(f'{k}={v}' for k, v in kw.items() if k not in ('code', 'audit')))

    # ── steps ──
    def static_ok(self, idea, code, rdir):
        """Static check + repair loop. Returns (code, ok)."""
        if not self.cfg.use_static_check:
            return code, True
        for attempt in range(self.cfg.max_repairs + 1):
            errs = codecheck.check(code, idea['name'], K.blueprints(self.cfg.blueprints_file))
            n = len(list(rdir.glob('static_check_*.json')))
            (rdir / f'static_check_{n}.json').write_text(json.dumps(errs, indent=1))
            self.event('static_check', attempt=attempt, n_errors=len(errs))
            if not errs:
                return code, True
            if attempt == self.cfg.max_repairs:
                break
            self.stats['static_repairs'] += 1
            code = self.synth.repair(self.spec, idea, code, '\n'.join(errs), 'static')
        return code, False

    def render_ok(self, idea, code, rdir, variant, repair=True):
        """Render one variant (seed = first spec seed), repairing crashes. Returns (code, RenderResult | None).
        repair=False (the nominal twin): the code must stay what rendered the anomaly clip, so no repairs."""
        seed = self.spec.seeds[0]
        view = 'both' if self.spec.camera == 'both' else self.spec.camera
        for attempt in range(self.cfg.max_repairs + 1):
            script = rdir / f'{idea["name"]}.py'
            script.write_text(code)
            out = rdir / 'out'
            res = self.renderer.render(self.cfg, script, seed, variant, view, out, self.spec.render_args(),
                                       log_dir=rdir)
            self.stats['renders'] += 1
            self.stats['render_s'] += res.seconds
            self.event('render', variant=variant, attempt=attempt, ok=res.ok, kind=res.kind, seconds=res.seconds)
            if res.ok:
                self.renderer.trim(self.cfg, out)
                if hasattr(self.renderer, 'probe') and not self.renderer.probe(self.cfg, res.clip_dir):
                    self.event('probe_failed', clip=res.clip_dir)
                return code, res
            if res.kind == 'infra':
                self.stats['infra_failures'] += 1
                if not self.renderer.server_alive(self.cfg):
                    raise RuntimeError(f'CARLA server at {self.cfg.host}:{self.cfg.port} is not reachable '
                                       f'({res.error}); restart it and resume')
                continue                                   # transient: same code again
            if attempt == self.cfg.max_repairs or not repair:
                break
            self.stats['crash_repairs'] += 1
            code = self.synth.repair(self.spec, idea, code, res.error, res.kind)
            code, ok = self.static_ok(idea, code, rdir)
            if not ok:
                return code, None
        return code, None

    def gates(self, metrics):
        fails = []
        if metrics.get('anomaly_start_frame') is None:
            fails.append('no anomaly frames were labelled: self.mark_start(i) was never called '
                         '(camera visibility of the anomaly window could not be evaluated)')
            return fails
        for v in self.spec.views:
            m = metrics.get(v) or {}
            if m.get('visible_s', 0) < self.cfg.min_visible_s:
                fails.append(f'{v} camera: the main actor "{metrics.get("main_role")}" is in view only '
                             f'{m.get("visible_s", 0)} s of the anomaly (need >= {self.cfg.min_visible_s} s)')
        return fails

    def collect(self, idea, clip, rdir, tag, frames_at=None):
        """Metrics, track checks and marked frames (full view with a red box on the main actor + a zoom crop).
        Returns (labels, metrics, frames, checks); frames = [{'caption', 'neutral', 'path', 'view', 'frame'}]."""
        L = evidence.load_labels(clip)
        role = evidence.pick_role(L, idea['main_role'])
        metrics = evidence.metrics(L, role, self.spec.views)
        variant = 'nominal' if tag == 'nominal' else 'anomaly'
        checks = []
        for v in self.spec.views:
            checks += [c for c in evidence.eval_checks(L, idea.get('checks'), variant, v)
                       if v == self.spec.views[0] or c['check'].get('metric') == 'visible_s']
        required = [dict(c, role=role if c.get('role') == '$main' else c.get('role'))
                    for c in self.cfg.required_checks]
        checks += evidence.eval_checks(L, required, variant, self.spec.views[0])
        seen, unique = set(), []        # the creator often copies the required checks into its own: report once
        for c in checks:
            k = json.dumps({f: c['check'].get(f) for f in ('metric', 'role', 'other', 'op', 'value', 'variant')},
                           sort_keys=True, default=str)
            if k not in seen:
                seen.add(k); unique.append(c)
        checks = unique
        fps = 1.0 / L.get('sim_dt', 0.039)
        ref = L.get('anomaly_start_frame') if variant == 'anomaly' else None
        ref = ref if ref is not None else (L.get('trigger_frame') or 0)
        shots = []
        for v in self.spec.views:
            video = Path(clip) / v / 'video.mp4'
            idx = frames_at.get(v, []) if frames_at else evidence.sample_frames(L, role, v, self.cfg.frames_per_clip)
            for f, full, zoom in self.renderer_extract(video, idx, rdir / 'frames', tag, v, L, role):
                cap = (evidence.frame_caption(L, f, role, v) if variant == 'anomaly'
                       else f'[nominal {v} frame {f}, {(f - ref) / fps:+.1f} s]')
                neutral = f'{v} camera, t = {(f - (L.get("trigger_frame") or 0)) / fps:+.1f} s'
                shots.append({'caption': cap, 'neutral': neutral + ' (full view)', 'path': full, 'view': v, 'frame': f})
                if zoom is not None:
                    strip = getattr(self.cfg, 'zoom_strip_s', 0.0)
                    how = (f' (zoom strip: the same crop at +0, +{strip:g}, +{2 * strip:g} s, left to right; the red '
                           f'box stays where the marked actor was in the first panel, so compare positions to see '
                           f'whether it moves or stands still)') if strip > 0 else ' (zoom on the marked person)'
                    shots.append({'caption': cap + (' zoom strip' if strip > 0 else ' zoom'), 'neutral': neutral + how,
                                  'path': zoom, 'view': v, 'frame': f})
        return L, metrics, shots, checks

    def renderer_extract(self, video, idx, out_dir, tag, view, L, role):
        if hasattr(self.renderer, 'extract'):
            return [(f, p, None) for f, p in self.renderer.extract(video, idx, out_dir, self.cfg.frame_width,
                                                                    f'{tag}_{view}')]
        return evidence.extract_marked(video, idx, out_dir, L, role, view, self.cfg.frame_width, prefix=f'{tag}_{view}',
                                       strip_s=getattr(self.cfg, 'zoom_strip_s', 0.0))

    def audit(self, idea, metrics, shots, nominal_shots=(), checks=()):
        self.stats['audits'] += 1
        return self.auditor.audit(self.spec, idea, metrics, shots, nominal_shots, checks)

    # ── main loop ──
    def run(self):
        t0 = time.time()
        result = {'accepted': False}
        try:
            result = self._run()
        except (LLMError, RuntimeError) as e:
            self.event('abort', error=str(e))
            result = {'accepted': False, 'error': str(e)}
        self.stats['llm_calls'] = getattr(self.llm, 'calls', 0)
        self.stats['wall_s'] = round(time.time() - t0, 1)
        self.stats['render_s'] = round(self.stats['render_s'], 1)
        result['stats'] = self.stats
        result['run_dir'] = str(self.dir)
        (self.dir / 'summary.json').write_text(json.dumps(result, indent=1, default=str))
        return result

    def _run(self):
        ideas = self.creator.propose(self.spec)
        (self.dir / 'ideas_0.json').write_text(json.dumps(ideas, indent=1))
        self.event('ideas', n=len(ideas), names=[i['name'] for i in ideas])
        history, k_idea, queue = [], 0, list(ideas)
        while queue and k_idea < self.cfg.max_ideas:
            idea = queue.pop(0)
            idir = self.dir / f'idea_{k_idea}'
            idir.mkdir(exist_ok=True)
            (idir / 'idea.json').write_text(json.dumps(idea, indent=1))
            self.event('idea', k=k_idea, name=idea['name'])
            code = self.synth.write(self.spec, idea)
            for rnd in range(self.cfg.max_iterations):
                self.stats['rounds'] += 1
                rdir = idir / f'round_{rnd}'
                rdir.mkdir(exist_ok=True)
                code, ok = self.static_ok(idea, code, rdir)
                (rdir / 'scene.py').write_text(code)
                if not ok:
                    self.event('give_up_static', round=rnd)
                    break
                code, res = self.render_ok(idea, code, rdir, 'anomaly')
                if res is None:
                    self.event('give_up_render', round=rnd)
                    break
                L, metrics, shots, checks = self.collect(idea, res.clip_dir, rdir, 'anomaly')
                metrics['scene_status_log'] = R.status_lines(res.log_path)
                metrics['track_checks'] = [c['message'] + (' PASS' if c['ok'] else ' FAIL') for c in checks]
                gate_fail = self.gates(metrics) + [f'track check failed: {c["message"]}' for c in checks if not c['ok']]
                metrics['gate_failures'] = gate_fail
                (rdir / 'metrics.json').write_text(json.dumps(metrics, indent=1))
                if self.cfg.use_auditor and (not gate_fail or self.cfg.audit_when_gates_fail):
                    audit = self.audit(idea, metrics, shots, checks=checks)
                else:
                    audit = {'verdict': 'fail' if gate_fail else 'pass', 'scores': {}, 'mean_score': None,
                             'issues': [{'severity': 'major', 'category': gate_category(g), 'description': g}
                                        for g in gate_fail], 'summary': 'programmatic gates only'}
                passed = audit['verdict'] == 'pass' and not gate_fail and (
                    audit.get('mean_score') is None or audit['mean_score'] >= self.cfg.min_audit_score)
                (rdir / 'audit.json').write_text(json.dumps(audit, indent=1))
                self.event('audit', round=rnd, verdict=audit['verdict'], mean=audit.get('mean_score'),
                           gates=len(gate_fail), passed=passed)

                if passed:                                   # the twin: same seed, same frames
                    _, res_n = self.render_ok(idea, code, rdir, 'nominal', repair=False)
                    if res_n is not None:
                        at = {}
                        for sh in shots:
                            if sh['frame'] not in at.setdefault(sh['view'], []):
                                at[sh['view']].append(sh['frame'])
                        at = {v: fs[:: max(1, len(fs) // max(1, self.cfg.nominal_frames))][: self.cfg.nominal_frames]
                              for v, fs in at.items()}
                        Ln, _, nshots, nchecks = self.collect(idea, res_n.clip_dir, rdir, 'nominal', frames_at=at)
                        (rdir / 'nominal_checks.json').write_text(json.dumps(nchecks, indent=1))
                        twin_ok = Ln.get('anomaly_start_frame') is None and all(c['ok'] for c in nchecks)
                        if self.cfg.use_auditor:
                            final = self.audit(idea, metrics, shots, nshots, checks + nchecks)
                            twin_ok = (twin_ok and final.get('nominal_clean', True) is not False
                                       and final.get('verdict') == 'pass'
                                       and (final.get('mean_score') is None or
                                            final['mean_score'] >= self.cfg.min_audit_score))
                            (rdir / 'audit_final.json').write_text(json.dumps(final, indent=1))
                        else:
                            final = audit
                        if twin_ok:
                            return self.accept(idea, code, rdir, res.clip_dir, res_n.clip_dir, rnd, metrics, final)
                        audit = dict(final, verdict='fail')
                        audit.setdefault('issues', []).append({'severity': 'major', 'category': 'nominal',
                                                               'description': 'the nominal twin is not clean: ' + '; '.join(
                                                                   c['message'] for c in nchecks if not c['ok'])})
                    else:
                        audit['issues'] = audit.get('issues', []) + [{'severity': 'major', 'category': 'nominal',
                                                                      'description': 'the nominal variant failed to render'}]

                if rnd == self.cfg.max_iterations - 1:
                    break
                if self.cfg.use_feedback_agent:
                    fb = self.feedback.advise(self.spec, idea, code, audit, metrics, history)
                else:
                    fb = {'route': 'code', 'diagnosis': audit.get('summary', ''),
                          'instructions': [i.get('description', str(i)) for i in audit.get('issues', [])] or
                          ['make the anomaly clearly visible and satisfy every rule']}
                (rdir / 'feedback.json').write_text(json.dumps(fb, indent=1))
                history.append({'iteration': rnd, 'diagnosis': fb.get('diagnosis', ''), 'route': fb['route']})
                self.event('feedback', round=rnd, route=fb['route'], n=len(fb['instructions']))
                if fb['route'] == 'concept':
                    self.stats['concept_resets'] += 1
                    new = self.creator.propose(self.spec, n=2, previous=idea,
                                               feedback=fb.get('diagnosis', '') + '\n' + '\n'.join(fb['instructions']))
                    (idir / f'ideas_revised_{rnd}.json').write_text(json.dumps(new, indent=1))
                    queue = new + queue
                    break
                code = self.synth.revise(self.spec, idea, code, fb['instructions'])
            k_idea += 1
        return {'accepted': False, 'reason': 'budget exhausted', 'history': history}

    def accept(self, idea, code, rdir, clip_a, clip_n, rnd, metrics, audit):
        acc = self.dir / 'accepted'
        acc.mkdir(exist_ok=True)
        (acc / f'{idea["name"]}.py').write_text(code)
        for c in (clip_a, clip_n):
            dst = acc / idea['name'] / Path(c).name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(c, dst)
        self.event('accepted', name=idea['name'], round=rnd)
        return {'accepted': True, 'name': idea['name'], 'round': rnd, 'scene': str(acc / f'{idea["name"]}.py'),
                'clips': [str(acc / idea['name'] / Path(c).name) for c in (clip_a, clip_n)], 'metrics': metrics,
                'audit': {k: audit.get(k) for k in ('scores', 'mean_score', 'verdict', 'summary')}}
