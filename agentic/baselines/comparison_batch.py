"""Frozen, bounded three-prompt diagnostic comparison; no generated-code edits.

Run from the repository with python -m agentic.baselines.comparison_batch ROOT.
Each method gets 12 LLM requests, 12000 output tokens and four render attempts.
ChatScene's two documented retrieval modes share its allowance. Input usage is
reported, not matched. Native method temperatures and feedback policies remain.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

from agentic import render as native_render
from agentic.config import load_config, REPO
from agentic.llm import ChatLLM, LLMError
from agentic.orchestrator import Run
from agentic.spec import load_spec

ENCODER_PY = '/home/carla2025/anaconda3/envs/qwen3_vl/bin/python'
SCENIC_PY = '/tmp/chatscene-runtime/bin/python'
UPSTREAM = '/tmp/chatscene-baseline-upstream'
CASES = {
    'lead_braking': (
        'A lead car brakes suddenly on a straight urban road',
        ['A passenger car initially drives forward in the same lane ahead of the ego car.',
         'The lead car then brakes abruptly to a complete stop and remains stopped for at least three seconds.',
         'The motion before braking and the subsequent stop must both be visible from a fixed roadside camera.'],
        ['The lead car continues forward at a steady speed without the abrupt stop.']),
    'cyclist_weaving': (
        'A cyclist weaves while riding along a straight urban road',
        ['A cyclist rides forward along the road ahead of the ego car.',
         'While continuing forward, the cyclist visibly swerves left and right at least twice across a lateral span of at least one metre.',
         'The cyclist and the changes of direction must be visible from a fixed roadside camera.'],
        ['The cyclist rides forward on a straight path at a steady speed.']),
    'pedestrian_cross_stop': (
        'A pedestrian crosses from the sidewalk and stops in the road',
        ['A pedestrian begins on the right sidewalk ahead of the ego car on a straight urban road.',
         'The pedestrian walks from the sidewalk into the nearest driving lane, then stops inside that lane for at least three seconds while the ego car approaches.',
         'The sidewalk start, walking motion, lane entry and stop must be visible from a fixed roadside camera.'],
        ['The same pedestrian walks along the sidewalk and never enters a driving lane.']),
}


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str))


class BoundedLLM(ChatLLM):
    def __init__(self, *args, max_calls=12, max_output=12000, **kwargs):
        super().__init__(*args, **kwargs)
        self.attempts = self.output_tokens = self.input_tokens = 0
        self.max_calls, self.max_output = max_calls, max_output

    def _trace(self, record):
        usage = record.get('usage') or {}
        if 'completion_tokens' not in usage or 'prompt_tokens' not in usage:
            raise LLMError('Missing server token accounting; stop rather than assume zero cost')
        self.output_tokens += usage['completion_tokens']
        self.input_tokens += usage['prompt_tokens']
        super()._trace(record)

    def chat(self, messages, temperature=0.2, max_tokens=4096, tag='', thinking=False):
        if self.attempts >= self.max_calls:
            raise LLMError('Comparison LLM request budget exhausted')
        remaining = self.max_output - self.output_tokens
        if remaining <= 0:
            raise LLMError('Comparison output-token budget exhausted')
        self.attempts += 1
        return super().chat(messages, temperature, min(max_tokens, remaining), tag, thinking)


class BoundedRenderer:
    def __init__(self, directory, limit=4):
        self.directory, self.limit, self.attempts = Path(directory), limit, 0

    def __getattr__(self, name):
        return getattr(native_render, name)

    def render(self, cfg, script, seed, variant, view, out_root, extra_args=(), log_dir=None):
        if self.attempts >= self.limit:
            raise RuntimeError('Comparison render budget exhausted')
        self.attempts += 1
        attempt = self.directory / 'render_attempts' / str(self.attempts)
        attempt.mkdir(parents=True, exist_ok=False)
        shutil.copy2(script, attempt / 'scene.py')
        # Preserve each exact attempt immediately, before the native loop can overwrite it.
        result = native_render.render(cfg, script, seed, variant, view, out_root, extra_args, log_dir)
        if result.log_path and result.log_path.exists():
            shutil.copy2(result.log_path, attempt / 'render.log')
        out_root = Path(out_root)
        for clip in out_root.glob('*/%s_%03d' % (variant, seed)):
            shutil.copytree(clip, attempt / clip.parent.name / clip.name)
        save(attempt / 'result.json', result.__dict__)
        return result


def command(cmd, logfile, timeout=900):
    with Path(logfile).open('w') as stream:
        try:
            result = subprocess.run([str(x) for x in cmd], cwd=REPO, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
            return result.returncode
        except subprocess.TimeoutExpired:
            stream.write('\nHarness timeout; attempt retained and no code repaired.\n')
            return 124


def prepare(root):
    if (root / 'protocol.json').exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_config(REPO / 'agentic/configs/carla0912_fewshot.json')
    cfg.tm_port = 8017
    save(root / 'config.json', cfg.to_json())
    protocol = {
        'cases': list(CASES), 'seed': 0, 'model': cfg.llm_model,
        'checkpoint_snapshot': 'fc034cfff751157913579611efad8462ac1be606',
        'limits_per_method_per_prompt': {'calls': 12, 'completion_tokens': 12000, 'renders': 4},
        'input_tokens': 'reported; no matched ceiling',
        'chatscene_modes': ['direct retrieval', 'LLM-assisted retrieval'],
        'chatscene_modes_share_budget': True,
        'repair_policy': 'Only native automatic repairs in our pipeline; no ChatScene repairs or manual scene edits.',
        'selection': 'All attempts retained; selected display clips identified explicitly, never counted as independent samples.',
        'limitations': ['Diagnostic adaptation, not the paper SafeBench evaluation.',
                       'Different ego controllers, site selection, cameras and clip durations.',
                       'Shared scenario request; our method also receives native nominal-twin requirements.',
                       'Existing library/few-shot examples retained; not a held-out benchmark.',
                       'One seed per prompt; no superiority or statistical significance claim.'],
    }
    for name, (title, rules, nominal) in CASES.items():
        case = root / name
        case.mkdir()
        description = title + '. ' + ' '.join(rules) + ' Daylight, clear weather.'
        spec = dict(title=title, anomaly_rules=rules, nominal_rules=nominal, camera='cctv',
                    constraints={'time_of_day': 'day', 'weather': 'ClearNoon', 'allow_street': True,
                                 'max_people': 4, 'seeds': [0]}, num_ideas=3)
        save(case / 'spec.json', spec)
        (case / 'description.txt').write_text(description + '\n')
    protocol['frozen_inputs_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(root.glob('*/spec.json')) + sorted(root.glob('*/description.txt'))}
    protocol['frozen_inputs_sha256']['config.json'] = hashlib.sha256((root / 'config.json').read_bytes()).hexdigest()
    save(root / 'protocol.json', protocol)


def run_case(root, name):
    case = root / name
    report = {'case': name, 'chatscene': [], 'ours': None}
    used = {'calls': 0, 'completion_tokens': 0, 'prompt_tokens': 0}
    for mode in ('direct', 'llm'):
        out = case / ('chatscene_' + mode)
        budget = case / (mode + '_remaining_budget.json')
        save(budget, {'calls': 12-used['calls'], 'completion_tokens': 12000-used['completion_tokens'],
                      'prompt_tokens': None})
        cmd = [ENCODER_PY, '-m', 'agentic.baselines.chatscene', '--upstream', UPSTREAM,
               '--spec', case / 'spec.json', '--description-file', case / 'description.txt',
               '--out', out, '--budget-json', budget]
        if mode == 'llm':
            cmd.append('--use-llm')
        print(name, 'ChatScene', mode, 'generation', flush=True)
        rc = command(cmd, case / (mode + '_generation.log'))
        entry = {'mode': mode, 'generation_returncode': rc}
        if (out / 'metadata.json').exists():
            meta = json.loads((out / 'metadata.json').read_text())
            for key in used:
                used[key] += meta.get('usage', {}).get(key, 0)
            entry['metadata'] = meta
        if rc == 0 and (out / 'scenario.scenic').exists():
            entry['compile_returncode'] = command([SCENIC_PY, '-m', 'agentic.baselines.chatscene_compile',
                                                   out / 'scenario.scenic'], out / 'compile.log')
            if entry['compile_returncode'] == 0:
                print(name, 'ChatScene', mode, 'render', flush=True)
                entry['render_returncode'] = command([SCENIC_PY, '-m', 'agentic.baselines.chatscene_render',
                    out / 'scenario.scenic', '--out', out / 'render', '--tm-port', '8017'], out / 'render.log', 1200)
        report['chatscene'].append(entry)
        report['chatscene_usage'] = used.copy()
        save(case / 'comparison.json', report)
    print(name, 'our pipeline', flush=True)
    cfg = load_config(root / 'config.json')
    out = case / 'ours'
    out.mkdir(exist_ok=False)
    llm = BoundedLLM(cfg.llm_url, cfg.llm_model, timeout=cfg.llm_timeout_s, trace_path=out / 'llm_trace.jsonl')
    renderer = BoundedRenderer(out)
    started = time.monotonic()
    try:
        result = Run(load_spec(case / 'spec.json'), cfg, llm, out, renderer=renderer,
                     log=lambda msg: print(name, msg, flush=True)).run()
        report['ours'] = result
    except Exception as exc:
        (out / 'exception.txt').write_text(traceback.format_exc())
        report['ours'] = {'accepted': False, 'error': repr(exc)}
    report['ours_usage'] = {'calls': llm.attempts, 'prompt_tokens': llm.input_tokens,
                            'completion_tokens': llm.output_tokens, 'renders': renderer.attempts,
                            'wall_s': round(time.monotonic()-started, 2)}
    save(case / 'comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    prepare(root)
    if args.prepare_only:
        return
    if (root / 'batch_started.json').exists():
        raise SystemExit('Refusing to overwrite existing attempts; use a new run root')
    save(root / 'batch_started.json', {'time_unix': time.time(), 'pid': os.getpid()})
    reports = []
    for name in CASES:
        reports.append(run_case(root, name))
        save(root / 'results.json', reports)
    save(root / 'batch_finished.json', {'time_unix': time.time()})


if __name__ == '__main__':
    main()
