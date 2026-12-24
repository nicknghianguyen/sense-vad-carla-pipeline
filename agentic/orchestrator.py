"""The loop: spec -> ideas -> code -> (static check / repair) -> render anomaly -> evidence -> audit -> feedback ->
revise ... -> render the nominal twin -> final audit -> accept.

Everything is written under runs/<stamp>_<title>/ so a run can be inspected and its statistics reproduced:
  spec.json, config.json, llm_trace.jsonl (every prompt + answer), events.jsonl (one line per step),
  idea_<k>/round_<j>/{scene.py, static_check.json, render logs, out/, frames/, metrics.json, audit.json,
  feedback.json}, accepted/<name>.py + clips, summary.json
"""
import json
import re
import shutil
import time
from pathlib import Path

from . import codecheck, evidence, knowledge as K, render as R
from .agents import Auditor, FeedbackAgent, SceneCreator, SceneSynthesizer
from .config import REPO
from .llm import LLMError


PERSON_KINDS = ('adult', 'child', 'police', 'person', 'pedestrian', 'walker')
STREET_METRICS = ('stopped_in_driving_lane_s', 'in_road_s')


def needs_street(idea, required=()):
    """True when an anomaly check needs a scripted person in the road (then the scene must set ALLOW_STREET)."""
    kinds = {a.get('role'): str(a.get('kind', '')).lower() for a in idea.get('actors', []) if isinstance(a, dict)}
    for c in list(idea.get('checks') or []) + list(required or []):
        role = idea.get('main_role') if c.get('role') == '$main' else c.get('role')
        if (c.get('metric') in STREET_METRICS and c.get('variant', 'anomaly') == 'anomaly'
                and c.get('op') in ('>=', '>') and float(c.get('value', 0)) > 0
                and any(k in kinds.get(role, '') for k in PERSON_KINDS)):
            return True
    return False


def relax_check(idea, w, checks, request_text):
    """cfg.relax_invented_thresholds: loosen ONE failing creator check by at most 30% to a value its measurement
    passes, only if the old threshold's number is not in the request (held-out set A v6: sidewalk_share 0.79 vs an
    invented >= 0.8; attacker-victim final gap 1.78 vs an invented <= 1.5). Returns the change or None."""
    try:
        new = float(w['relax_to'])
    except (TypeError, ValueError):
        return None
    for c in idea.get('checks') or []:
        if c.get('metric') != w.get('metric') or c.get('variant', 'anomaly') != w.get('variant', 'anomaly') or (
                w.get('role') not in (None, c.get('role'))):
            continue
        ev = next((e for e in checks if not e['ok'] and e['check'].get('metric') == c.get('metric')
                   and e['check'].get('variant', 'anomaly') == c.get('variant', 'anomaly')
                   and e['check'].get('op') == c.get('op') and e['check'].get('value') == c.get('value')), None)
        if ev is None or ev.get('measured') is None:
            continue
        old, op, x = float(c['value']), c['op'], float(ev['measured'])
        nums = {float(n) for n in re.findall(r'\d+(?:\.\d+)?', request_text)}
        words = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'eight': 8, 'ten': 10, 'twelve': 12,
                 'fifteen': 15, 'half': .5}
        nums |= {float(v) for k, v in words.items() if re.search(r'\b' + k + r'\b', request_text)}
        if old in nums or old == 0:
            return None
        looser = (op in ('>=', '>') and old * .7 <= new < old) or (op in ('<=', '<') and old < new <= old * 1.3)
        if not looser or not evidence.OPS[op](x, new):
            return None
        c['value'] = new
        return dict(c, relaxed_from=old, measured=x)
    return None


def check_history(log):
    """{check: 'round 0: 0.68, need >= 0.7 FAIL; round 1: 0.68, need >= 0.7 FAIL (UNCHANGED after the code revision)'}
    for checks seen in more than one round (held-out set A, assault: the same two creator checks failed with identical
    values for three rounds while the feedback kept rewriting the code)."""
    out = {}
    keys = {k for _, d in log for k in d}
    for k in sorted(keys):
        vals = [(r, d[k]) for r, d in log if k in d]
        if len(vals) < 2:
            continue
        txt = '; '.join(f'round {r}: {v}' for r, v in vals)
        if all(v == vals[0][1] for _, v in vals) and vals[-1][1].endswith('FAIL'):
            txt += ' (UNCHANGED after the code revision(s))'
        out[k] = txt
    return out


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
        evidence.SPEED_FROM_POSITIONS = bool(getattr(cfg, 'speed_from_positions', False))
        evidence.CONTACT_FRAME = bool(getattr(cfg, 'contact_frame', False))
        self.check_log = []                         # cfg.check_history: [(round, {check message key: value text})]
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
        for client in {id(llm): llm, id(audit_llm or llm): audit_llm or llm}.values():
            if getattr(cfg, 'llm_extra', None):
                client.extra = dict(cfg.llm_extra)
            if getattr(cfg, 'loop_guard', False):
                client.loop_guard = True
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
            errs = codecheck.check(code, idea['name'], K.blueprints(self.cfg.blueprints_file),
                                   needs_street=needs_street(idea, self.cfg.required_checks),
                                   carla_types=getattr(self.cfg, 'codecheck_types', False),
                                   track_all=getattr(self.cfg, 'track_all_actors', False))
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
            short = metrics.get('anomaly_len_s')
            if (getattr(self.cfg, 'visibility_short_events', False) and short is not None
                    and short < self.cfg.min_visible_s and m.get('visible_share', 0) >= .9):
                continue        # set A v7 vandalism: a 1.17 s knock-over, 100% in view, failed the fixed 3 s rule
            if m.get('visible_s', 0) < self.cfg.min_visible_s:
                fails.append(f'{v} camera: the main actor "{metrics.get("main_role")}" is in view only '
                             f'{m.get("visible_s", 0)} s of the anomaly (need >= {self.cfg.min_visible_s} s)')
        return fails

    def jump_fails(self, L):
        if getattr(self.cfg, 'check_history', False):                 # set-A improvements on: more specific text
            return [f'realism: "{r}" jumps {v} m/s in one frame at frame {i}' + (
                    f' after standing still for {still} frames: it was not moved before then (a held prop must be '
                    f'attached/updated every tick from setup on, not only once its holder starts moving)' if still >= 10
                    else ' (teleported by set_transform: every new position must continue from the previous tick\'s '
                         'position; never jump to a separately computed point)')
                    for r, v, i, still in evidence.track_jumps(L, getattr(self.cfg, 'jump_ratio', 0.0), with_still=True)]
        return self._jump_fails_v1(L)

    def _jump_fails_v1(self, L):
        return [f'realism: "{r}" jumps {v} m/s in one frame at frame {i} (teleported by set_transform; move it by a '
                f'small step every tick, from where it is, never to a separately computed position)'
                for r, v, i in evidence.track_jumps(L, getattr(self.cfg, 'jump_ratio', 0.0))]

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
            best = None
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
                accepted, audit, metrics, checks = self._judge(idea, code, rdir, rnd, res)
                if accepted:
                    return accepted
                if getattr(self.cfg, 'revise_from_best', False):
                    n_fail = len(metrics.get('gate_failures') or []) + (0 if audit.get('verdict') == 'pass' else 1)
                    if best is None or n_fail <= best[0]:
                        best = (n_fail, code, audit, metrics, checks, rnd, res, rdir)
                    elif rnd < self.cfg.max_iterations - 1:
                        # held-out set A v6 assault: round 2 broke a nearly-correct round-0 scene
                        self.event('revert_to_best', round=rnd, failing=n_fail, best_round=best[5], best_failing=best[0])
                        history.append({'iteration': rnd, 'diagnosis': f'this revision made things worse ({n_fail} '
                                        f'failures vs {best[0]} in round {best[5]}); reverted to round {best[5]}',
                                        'route': 'code'})
                        _, code, audit, metrics, checks, _, res, rdir = best

                if rnd == self.cfg.max_iterations - 1:
                    break
                if getattr(self.cfg, 'check_history', False):
                    self.check_log.append((rnd, {c['message'].split(' = ')[0]: c['message'].split(' = ')[-1]
                                                 + (' PASS' if c['ok'] else ' FAIL') for c in checks}))
                    metrics['check_history'] = check_history(self.check_log)
                if self.cfg.use_feedback_agent:
                    fb = self.feedback.advise(self.spec, idea, code, audit, metrics, history)
                else:
                    fb = {'route': 'code', 'diagnosis': audit.get('summary', ''),
                          'instructions': [i.get('description', str(i)) for i in audit.get('issues', [])] or
                          ['make the anomaly clearly visible and satisfy every rule']}
                (rdir / 'feedback.json').write_text(json.dumps(fb, indent=1))
                if getattr(self.cfg, 'feedback_can_drop_checks', False) and fb.get('wrong_checks'):
                    dropped = self.drop_checks(idea, fb['wrong_checks'], checks)
                    self.event('drop_checks', round=rnd, asked=len(fb['wrong_checks']), dropped=dropped)
                    if dropped:
                        (idir / 'idea.json').write_text(json.dumps(idea, indent=1))
                        accepted, _, _, _ = self._judge(idea, code, rdir, rnd, res, sfx='_rejudge')
                        if accepted:
                            return accepted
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

    def _judge(self, idea, code, rdir, rnd, res, sfx=''):
        """Measure, gate and audit one rendered anomaly clip; on a pass render and judge its nominal twin.
        Returns (accept result or None, audit, metrics, checks). sfx names the files of a re-judge."""
        L, metrics, shots, checks = self.collect(idea, res.clip_dir, rdir, 'anomaly')
        metrics['scene_status_log'] = R.status_lines(res.log_path)
        if getattr(self.cfg, 'lane_timeline', False):
            metrics['lane_timeline'] = evidence.lane_timeline(L)
        metrics['track_checks'] = [c['message'] + (' PASS' if c['ok'] else ' FAIL') for c in checks]
        gate_fail = self.gates(metrics) + [f'track check failed: {c["message"]}' for c in checks if not c['ok']]
        gate_fail += self.jump_fails(L)
        metrics['gate_failures'] = gate_fail
        (rdir / f'metrics{sfx}.json').write_text(json.dumps(metrics, indent=1))
        if self.cfg.use_auditor and (not gate_fail or self.cfg.audit_when_gates_fail):
            audit = self.audit(idea, metrics, shots, checks=checks)
        else:
            audit = {'verdict': 'fail' if gate_fail else 'pass', 'scores': {}, 'mean_score': None,
                     'issues': [{'severity': 'major', 'category': gate_category(g), 'description': g}
                                for g in gate_fail], 'summary': 'programmatic gates only'}
        passed = audit['verdict'] == 'pass' and not gate_fail and (
            audit.get('mean_score') is None or audit['mean_score'] >= self.cfg.min_audit_score)
        (rdir / f'audit{sfx}.json').write_text(json.dumps(audit, indent=1))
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
                (rdir / f'nominal_checks{sfx}.json').write_text(json.dumps(nchecks, indent=1))
                twin_ok = Ln.get('anomaly_start_frame') is None and all(c['ok'] for c in nchecks)
                if self.jump_fails(Ln):
                    twin_ok = False
                    self.event('twin_jump', round=rnd, jumps=self.jump_fails(Ln))
                if self.cfg.use_auditor:
                    if getattr(self.cfg, 'twin_only_final', False):
                        final = self.auditor.twin_only(self.spec, idea, audit, nshots, nchecks)
                    else:
                        final = self.audit(idea, metrics, shots, nshots, checks + nchecks)
                    twin_ok = (twin_ok and final.get('nominal_clean', True) is not False
                               and final.get('verdict') == 'pass'
                               and (final.get('mean_score') is None or
                                    final['mean_score'] >= self.cfg.min_audit_score))
                    (rdir / f'audit_final{sfx}.json').write_text(json.dumps(final, indent=1))
                else:
                    final = audit
                if twin_ok:
                    return self.accept(idea, code, rdir, res.clip_dir, res_n.clip_dir, rnd, metrics, final), final, metrics, checks
                audit = dict(final, verdict='fail')
                audit.setdefault('issues', []).append({'severity': 'major', 'category': 'nominal',
                                                       'description': 'the nominal twin is not clean: ' + '; '.join(
                                                           c['message'] for c in nchecks if not c['ok'])})
            else:
                audit['issues'] = audit.get('issues', []) + [{'severity': 'major', 'category': 'nominal',
                                                              'description': 'the nominal variant failed to render'}]
        return None, audit, metrics, checks

    def drop_checks(self, idea, wrong, checks):
        """cfg.feedback_can_drop_checks: remove at most one FAILING creator check that the feedback agent says
        contradicts a quoted request sentence; the quote must be in the request and one anomaly check must remain."""
        text = ' '.join(self.spec.anomaly_rules + self.spec.nominal_rules + [self.spec.title]).lower()
        failing = [c['check'] for c in checks if not c['ok']]
        own = idea.get('checks') or []
        for w in wrong if isinstance(wrong, list) else []:
            if not isinstance(w, dict):
                continue
            if getattr(self.cfg, 'relax_invented_thresholds', False) and w.get('relax_to') not in (None, ''):
                r = relax_check(idea, w, checks, text)
                if r:
                    return [r]
                if not w.get('contradicts'):
                    continue
            # set A v7 car_break_in: quotes carry a rule label ('A2. A person walks ...') -> strip it
            quote = re.sub(r'^\s*\(?[AN]\d+\)?[.:)]?\s*', '', str(w.get('contradicts', '')).strip().strip('"'),
                           flags=re.I).strip().strip('"').lower()
            if len(quote) < 10 or quote not in text:
                continue
            for c in own:
                if (c.get('metric') == w.get('metric') and c.get('variant', 'anomaly') == w.get('variant', 'anomaly')
                        and (w.get('role') in (None, c.get('role'))) and any(
                            f.get('metric') == c.get('metric') and f.get('variant', 'anomaly') == c.get('variant', 'anomaly')
                            and f.get('op') == c.get('op') and f.get('value') == c.get('value') for f in failing)):
                    rest = [x for x in own if x is not c]
                    if not any(x.get('variant', 'anomaly') == 'anomaly' for x in rest):
                        return []
                    idea['checks'] = rest
                    return [dict(c, contradicts=w.get('contradicts'))]
        return []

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
