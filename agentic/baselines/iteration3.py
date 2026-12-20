"""Iteration 3: rerun our pipeline on the frozen three pilot specs with generation revision 3 and the fixed evaluator.

Same specs (byte-identical to iteration 1), seed, model and ceilings as iteration 2. Changes are listed in
protocol.json and docs/AGENTIC_ITERATION3.md. No generated scene is edited; ChatScene is never run or changed.
  python3 -m agentic.baselines.iteration3 runs/comparison_3cases_iteration3_<date> [--prepare-only]
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import traceback
from pathlib import Path

from agentic.baselines.comparison_batch import BoundedLLM, BoundedRenderer, save
from agentic.baselines.iteration2 import check
from agentic.config import load_config, REPO
from agentic.orchestrator import Run
from agentic.spec import load_spec

# Iteration-2 contracts, except that "ahead of the ego in its lane" is tested at the anomaly onset (nominal: at the
# key moment) instead of at the trigger: the runner keeps the ego ~VIEW_GAP + key_s*speed back at the trigger,
# often still on the approach road, so the trigger-time test could not pass for a correctly timed scene.
CONTRACTS = {
    'lead_braking': [check('is_passenger_car','==',1),check('ahead_same_lane_at_onset','==',1),
        check('xy_max_speed','>=',2),check('stop_after_motion_s','>=',3),check('braking_time_s','<=',1.5),
        check('xy_max_speed','>=',2,'nominal'),check('stop_after_motion_s','<=',.5,'nominal')],
    'cyclist_weaving': [check('is_bicycle','==',1),check('ahead_same_lane_at_onset','==',1),
        check('forward_progress_m','>=',5),check('lateral_span_m','>=',1),check('lateral_reversals','>=',2),
        check('is_bicycle','==',1,'nominal'),check('forward_progress_m','>=',5,'nominal'),
        check('lateral_span_m','<=',.7,'nominal')],
    'pedestrian_cross_stop': [check('starts_on_sidewalk','==',1),check('stopped_in_driving_lane_s','>=',3),
        check('starts_on_sidewalk','==',1,'nominal'),check('sidewalk_share','>=',.95,'nominal'),
        check('in_road_s','<=',.1,'nominal')],
}
CHANGES = [
    'evaluator: lateral/forward metrics about a line fitted to the actor path (iteration-2 route frame read a '
    'straight ride past the ego turn as 12-14 m lateral)',
    'evaluator: motion summary for along-road movers uses the same line frame (fed the feedback agent wrong numbers)',
    'evaluator: ahead_same_lane_at_onset replaces ahead_same_lane_at_trigger in the contracts',
    'evaluator: CCTV visibility counts only within 40 m (was 60 m)',
    'auditor evidence: each zoom is a 3-panel strip (t, +0.5 s, +1 s) of one fixed crop so stops/motion are '
    'visible (iteration 2: stills of a measured 7.6 s stop were read as walking across)',
    'evaluator: duplicate checks reported once; gate categories; no zero-visibility gate without a labelled window',
    'generation revision 3: trigger-gated choreography, key() meaning, site along-range, ego speed, distance '
    'budget, cctv_focus over the whole path, mark_start on the transition tick',
    'generation revision 3: task-shaped car-braking kinematics and bicycle amplitude notes (development leakage '
    'from the iteration-2 failures on these same prompts)',
]


def prepare(root, previous):
    if (root/'protocol.json').exists():
        return
    protocol = {'iteration': 3, 'purpose': 'development rerun of known failures, not held-out evaluation',
                'previous': [str(previous), str(REPO/'runs/comparison_3cases_iteration2_20261215')],
                'model': 'gemma-4-12b-it-Q4_K_M', 'snapshot': 'fc034cfff751157913579611efad8462ac1be606',
                'limits': {'calls': 12, 'completion_tokens': 12000, 'renders': 4},
                'input_tokens': 'reported, not capped; no equal-total-cost claim',
                'contracts': 'hand-authored from the unchanged user requirements; independent of creator output',
                'manual_scene_edits': False, 'chatscene': 'reuse frozen iteration-1 results, no edits or new calls',
                'cases': list(CONTRACTS), 'changes': CHANGES, 'spec_sha256': {}}
    for name, checks in CONTRACTS.items():
        case = root/name; case.mkdir()
        for f in ('spec.json', 'description.txt'):
            shutil.copy2(previous/name/f, case/f)
        cfg = load_config(previous/'config.json'); cfg.generation_revision = 3; cfg.required_checks = checks
        cfg.tm_port = 8017; cfg.max_ideas = 1; cfg.max_iterations = 3; cfg.max_repairs = 2
        cfg.audit_when_gates_fail = False
        cfg.cctv_max_dist_m = 40.0
        cfg.zoom_strip_s = 0.5
        cfg.extra_render_args = list(cfg.extra_render_args) + ['--actor-manifest']
        save(case/'config.json', cfg.to_json())
        protocol['spec_sha256'][name] = hashlib.sha256((case/'spec.json').read_bytes()).hexdigest()
    snapshot = root/'source_snapshot'; hashes = {}
    files = (list((REPO/'agentic').rglob('*.py')) + list((REPO/'agentic/fewshot').rglob('*.md'))
             + list((REPO/'agentic/fewshot').rglob('*.json')))
    files += [REPO/'scenes'/f for f in ('kit.py', 'scene_utils.py', 'extras.py')]
    for p in sorted(files):
        rel = p.relative_to(REPO); q = snapshot/rel; q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, q)
        hashes[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
    save(root/'source_sha256.json', hashes); save(root/'protocol.json', protocol)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    p.add_argument('--previous', type=Path, default=REPO/'runs/comparison_3cases_20261214')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--cases', nargs='*', default=list(CONTRACTS))
    args = p.parse_args()
    root = args.root.resolve(); root.mkdir(parents=True, exist_ok=True); prepare(root, args.previous.resolve())
    if args.prepare_only:
        return
    run_cases(root, args.cases)


def run_cases(root, cases):
    results = []
    for name in cases:
        case = root/name; out = case/'ours'
        if out.exists():
            raise SystemExit(f'{out} exists: refusing to overwrite (use a recovery script)')
        cfg = load_config(case/'config.json'); out.mkdir()
        save(case/'started.json', {'pid': os.getpid(), 'time': time.time()})
        llm = BoundedLLM(cfg.llm_url, cfg.llm_model, timeout=cfg.llm_timeout_s, trace_path=out/'llm_trace.jsonl')
        renderer = BoundedRenderer(out); started = time.monotonic()
        try:
            result = Run(load_spec(case/'spec.json'), cfg, llm, out, renderer=renderer,
                         log=lambda msg: print(name, msg, flush=True)).run()
        except Exception as exc:
            (out/'exception.txt').write_text(traceback.format_exc()); result = {'accepted': False, 'error': repr(exc)}
        result.update(case=name, usage={'calls': llm.attempts, 'prompt_tokens': llm.input_tokens,
                      'completion_tokens': llm.output_tokens, 'renders': renderer.attempts},
                      wall_s=round(time.monotonic()-started, 2))
        save(case/'result.json', result); results.append(result)
        save(root/f'results_{"_".join(cases)}.json' if cases != list(CONTRACTS) else root/'results.json',
             results)


if __name__ == '__main__':
    main()
