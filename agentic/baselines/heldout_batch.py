"""Held-out comparison: our final pipeline (iteration 5g) vs ChatScene on 15 anomaly types it was never tuned on.

  python3 -m agentic.baselines.heldout_batch runs/heldout_<date> [--prepare-only] [--cases a b ...]
  python3 -m agentic.baselines.heldout_eval  runs/heldout_<date>          (scoring, after the batch)

Same harness as comparison_batch (per method per case: 12 LLM calls, 12,000 output tokens, 4 renders; ChatScene's
direct and LLM-assisted retrieval share its allowance). Our pipeline runs with the iteration-5g configuration EXCEPT the
two hand-authored, case-specific inputs of the pilot: no required (contract) checks and no rule->check map. Both
methods receive only the spec text; the scoring contracts in agentic/heldout/specs.py are hidden from both.
The agentic/ source is snapshotted (tar + sha256) before the first case runs. A case that was interrupted is moved to
<case>.partial_<n> and rerun from scratch on restart; finished cases are skipped.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from agentic.baselines import comparison_batch as CB
from agentic.config import load_config, REPO
from agentic.heldout import specs as HS
_A_CASES = tuple(HS.CASES)

BASE_CONFIG = REPO / 'runs/comparison_3cases_iteration5g_20261220/lead_braking/config.json'
CARLA_PY = '/home/carla2025/anaconda3/envs/sensevad_912/bin/python'


def carla_alive(timeout=8):
    r = subprocess.run([CARLA_PY, '-c', 'import carla,sys; c=carla.Client("localhost",2000); c.set_timeout(%d); '
                        'print(c.get_world().get_map().name)' % timeout], capture_output=True, text=True,
                       timeout=timeout + 30)
    return r.returncode == 0


def restart_carla(root, why):
    """Fresh CARLA server (infrastructure only; never changes a method's inputs). Held-out set A: the 0.9.12 server
    segfaulted twice mid-batch (around ChatScene Town05 <-> kit-site map switches, with ~10 GB of the 16 GB GPU taken
    by the model server). Every restart is logged in <root>/carla_restarts.jsonl."""
    carla_root = os.environ.get('CARLA_ROOT')
    if not carla_root or not (Path(carla_root) / 'CarlaUE4.sh').exists():
        raise SystemExit('CARLA_ROOT must point at the CARLA install to restart the server')
    subprocess.run(['pkill', '-f', 'CarlaUE4-Linux-Shipping'], check=False)
    time.sleep(5)
    log = open(root / 'carla_server.log', 'a')
    subprocess.Popen(['./CarlaUE4.sh', '-RenderOffScreen', '-nosound', '-carla-rpc-port=2000'], cwd=carla_root,
                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    ok = False
    for _ in range(36):
        time.sleep(5)
        if carla_alive():
            ok = True
            break
    with open(root / 'carla_restarts.jsonl', 'a') as f:
        f.write(json.dumps({'time_unix': time.time(), 'why': why, 'ok': ok}) + '\n')
    if not ok:
        raise SystemExit('CARLA did not come back after a restart')
    print('CARLA restarted:', why, flush=True)


def infra_failed(case):
    """True when the case hit a dead simulator (its attempts then say nothing about either method)."""
    comp = case / 'comparison.json'
    text = comp.read_text() if comp.exists() else ''
    logs = ' '.join(p.read_text(errors='replace')[-3000:] for p in case.glob('chatscene_*/render.log'))
    return 'not reachable' in text or 'time-out of 60000ms while waiting for the simulator' in text + logs


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# v6 = the improvements drawn from the set-A held-out run (docs/AGENTIC_HELDOUT.md); all flags off in v5g
V6_FLAGS = dict(generation_revision=6, loop_guard=True, revise_token_cap=True, lane_timeline=True,
                feedback_can_drop_checks=True, twin_only_final=True, speed_from_positions=True, check_history=True,
                codecheck_types=True, track_all_actors=True)
# v7 = v6 + the improvements drawn from the set-A v6 rerun (runs/heldoutA_v6_20261221)
V7_FLAGS = dict(V6_FLAGS, generation_revision=7, keep_valid_ideas=True, feedback_travel=True,
                relax_invented_thresholds=True, revise_from_best=True, grounded_checks=True)
# v8 = v7 + the improvements drawn from the set-A v7 run (runs/heldoutA_v7_20261221); code-level fixes made during that
# run (tolerant quotes, idea salvage, drop fall-through, codecheck rules, down_s) apply to v7 and v8 configs alike
V8_FLAGS = dict(V7_FLAGS, contact_frame=True, visibility_short_events=True)
FLAGS = {'v6': V6_FLAGS, 'v7': V7_FLAGS, 'v8': V8_FLAGS}


def prepare(root, version='5g'):
    if (root / 'protocol.json').exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_config(BASE_CONFIG)
    cfg.required_checks = []
    cfg.rule_checks = {}
    for k, v in FLAGS.get(version, {}).items():
        setattr(cfg, k, v)
    CB.save(root / 'config.json', cfg.to_json())
    snap = root / 'source_snapshot.tar.gz'
    with tarfile.open(snap, 'w:gz') as tar:
        tar.add(REPO / 'agentic', arcname='agentic',
                filter=lambda t: None if '__pycache__' in t.name or t.name.endswith('.pyc') else t)
    git = lambda *a: subprocess.run(['git', *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    protocol = {
        'purpose': 'held-out comparison: anomaly types not used while developing the pipeline (iterations 1-5g used '
                   'only lead_braking, cyclist_weaving, pedestrian_cross_stop)',
        'cases': list(HS.CASES), 'seed': 0, 'model': cfg.llm_model,
        'sources': {k: v['source'] for k, v in HS.CASES.items()},
        'library_analog': {k: v['analog'] for k, v in HS.CASES.items()},
        'limits_per_method_per_case': {'calls': 12, 'completion_tokens': 12000, 'renders': 4},
        'ours_configuration': 'iteration 5g (generation revision 5, judge_uses_checks, jump gate) without required '
                              'contract checks and without the rule->check map' + (
                                  f'; + {version} flags ' + json.dumps(FLAGS[version]) if version in FLAGS else ''),
        'version': version,
        'scoring': 'hidden role-agnostic contracts (agentic/heldout/specs.py, sha256 below), applied identically to '
                   'our clips and ChatScene tracks by agentic/heldout/evaluate.py',
        'git_head': git('rev-parse', 'HEAD'), 'git_dirty_files': git('status', '--porcelain').splitlines(),
        'source_snapshot_sha256': sha(snap),
        'spec_set': Path(HS.__file__).name,
        'contracts_sha256': sha(HS.__file__),
        'evaluator_sha256': sha(REPO / 'agentic/heldout/evaluate.py'),
        'limitations': ['One seed per case; no significance claim.',
                        'ChatScene renders on Town05 with its own ego controller and camera; ours on the kit sites.',
                        'Our method also receives the nominal-twin rule; ChatScene has no nominal twin.',
                        'Retrieval libraries of both methods stay enabled; cases with a close analog in our scene '
                        'library are flagged and reported separately.'],
    }
    for name in HS.CASES:
        case = root / name
        case.mkdir()
        CB.save(case / 'spec.json', HS.spec_json(name))
        (case / 'description.txt').write_text(HS.description(name) + '\n')
    protocol['frozen_inputs_sha256'] = {str(p.relative_to(root)): sha(p) for p in
                                        sorted(root.glob('*/spec.json')) + sorted(root.glob('*/description.txt'))}
    protocol['frozen_inputs_sha256']['config.json'] = sha(root / 'config.json')
    CB.save(root / 'protocol.json', protocol)


def run_case_ours(root, name):
    """Our pipeline only (ChatScene is unchanged between pipeline versions; its set-A attempts are reused)."""
    from agentic.llm import LLMError  # noqa: F401
    from agentic.orchestrator import Run
    from agentic.spec import load_spec
    case = root / name
    report = {'case': name, 'chatscene': [], 'ours': None, 'ours_only': True}
    cfg = load_config(root / 'config.json')
    out = case / 'ours'
    out.mkdir(exist_ok=False)
    llm = CB.BoundedLLM(cfg.llm_url, cfg.llm_model, timeout=cfg.llm_timeout_s, trace_path=out / 'llm_trace.jsonl')
    renderer = CB.BoundedRenderer(out)
    started = time.monotonic()
    try:
        report['ours'] = Run(load_spec(case / 'spec.json'), cfg, llm, out, renderer=renderer,
                             log=lambda msg: print(name, msg, flush=True)).run()
    except Exception as exc:
        import traceback
        (out / 'exception.txt').write_text(traceback.format_exc())
        report['ours'] = {'accepted': False, 'error': repr(exc)}
    report['ours_usage'] = {'calls': llm.attempts, 'prompt_tokens': llm.input_tokens,
                            'completion_tokens': llm.output_tokens, 'renders': renderer.attempts,
                            'wall_s': round(time.monotonic() - started, 2)}
    CB.save(case / 'comparison.json', report)
    return report


def finished(case):
    f = case / 'comparison.json'
    return f.exists() and 'ours_usage' in json.loads(f.read_text())


def reset_partial(root, name, force=False):
    case = root / name
    if not any(p.name not in ('spec.json', 'description.txt') for p in case.iterdir()):
        return
    n = 0
    while (root / f'{name}.partial_{n}').exists():
        n += 1
    shutil.move(str(case), str(root / f'{name}.partial_{n}'))
    case.mkdir()
    CB.save(case / 'spec.json', HS.spec_json(name))
    (case / 'description.txt').write_text(HS.description(name) + '\n')
    print(name, f'interrupted earlier: moved to {name}.partial_{n}', flush=True)


def main():
    global HS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--cases', nargs='*', default=list(HS.CASES))
    p.add_argument('--restart-carla', action='store_true', help='fresh CARLA server before every case')
    p.add_argument('--version', choices=['5g', 'v6', 'v7', 'v8'], default='5g', help='pipeline configuration (set at prepare)')
    p.add_argument('--ours-only', action='store_true', help='run only our pipeline (ChatScene is reused from set A)')
    p.add_argument('--set', choices=['A', 'B'], default='A', help='spec set: A = specs.py, B = specs_b.py')
    args = p.parse_args()
    if args.set == 'B':
        from agentic.heldout import specs_b as HS_B
        HS = HS_B
        if args.cases == list(_A_CASES):
            args.cases = list(HS.CASES)
    root = args.root.resolve()
    prepare(root, args.version)
    if args.prepare_only:
        return
    CB.save(root / f'batch_started_{int(time.time())}.json', {'time_unix': time.time(), 'pid': os.getpid(),
                                                              'cases': args.cases})
    for name in args.cases:
        if finished(root / name) and not infra_failed(root / name):
            print(name, 'already finished: skipped', flush=True)
            continue
        for attempt in range(2):
            if (root / name / 'comparison.json').exists() or attempt:
                reset_partial(root, name, force=True)
            else:
                reset_partial(root, name)
            if args.restart_carla or not carla_alive():
                restart_carla(root, f'before {name} (attempt {attempt})')
            print(name, 'start', flush=True)
            (run_case_ours if args.ours_only else CB.run_case)(root, name)
            if not infra_failed(root / name):
                break
            print(name, 'hit a dead simulator: restarting CARLA and rerunning the case', flush=True)
        print(name, 'done', flush=True)
    CB.save(root / 'batch_finished.json', {'time_unix': time.time()})


if __name__ == '__main__':
    main()
