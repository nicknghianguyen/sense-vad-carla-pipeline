"""Resume two infrastructure-interrupted attempts without regenerating past LLM answers.

Specific to the recorded three-case pilot. Run only after its sequential batch finishes.
All failed attempts and charges remain; no ChatScene code is changed.
"""
import argparse
import json
import shutil
from pathlib import Path

from agentic.baselines.comparison_batch import (BoundedLLM, BoundedRenderer, SCENIC_PY,
                                                command, save)
from agentic.config import load_config
from agentic.llm import LLMError, _redact_images
from agentic.orchestrator import Run
from agentic.render import RenderResult
from agentic.spec import load_spec


class ReplayPrefix(BoundedLLM):
    def __init__(self, *args, records, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = list(records)
        self.calls = self.attempts = len(records)
        self.input_tokens = sum(r['usage']['prompt_tokens'] for r in records)
        self.output_tokens = sum(r['usage']['completion_tokens'] for r in records)

    def chat(self, messages, temperature=.2, max_tokens=4096, tag='', thinking=False):
        if not self.pending:
            return super().chat(messages, temperature, max_tokens, tag, thinking)
        row = self.pending.pop(0)
        if tag != row['tag'] or _redact_images(messages) != row['messages']:
            raise LLMError('Recovery prefix differs from saved request; refusing to regenerate or alter it')
        self.last_finish = row.get('finish')
        print('Replay saved answer:', tag, flush=True)
        return row['answer']


class ReplayRenders(BoundedRenderer):
    """Reuse completed renders and existing map probes during infrastructure recovery."""
    def __init__(self, *args, completed=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.completed = list(completed)
        self.replaying = False

    def render(self, *args, **kwargs):
        self.replaying = bool(self.completed)
        if not self.replaying:
            return super().render(*args, **kwargs)
        record = self.completed.pop(0)
        old_cmd = record['cmd']
        if (Path(args[1]).read_bytes() != Path(old_cmd[1]).read_bytes() or
                str(args[2]) != old_cmd[old_cmd.index('--seed')+1] or
                args[3] != old_cmd[old_cmd.index('--variant')+1]):
            raise RuntimeError('Recovery render differs from saved code/seed/variant; refusing reuse')
        for key in ('clip_dir', 'log_path'):
            if record.get(key): record[key] = Path(record[key])
        return RenderResult(**record)

    def trim(self, *args, **kwargs):
        if self.replaying: return True
        from agentic import render
        return render.trim(*args, **kwargs)

    def probe(self, *args, **kwargs):
        if self.replaying: return True
        from agentic import render
        return render.probe(*args, **kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('root', type=Path); args = ap.parse_args()
    root = args.root.resolve()
    if not (root/'batch_finished.json').exists():
        raise SystemExit('Wait for the sequential batch to finish before recovery')
    if (root/'recovery_started.json').exists():
        raise SystemExit('Recovery already attempted; refusing overwrite')
    save(root/'recovery_started.json', {'reason': 'CARLA process stopped and subsequent connection timeouts',
                                      'retain_charges': True, 'manual_scene_edits': False})
    case = root/'cyclist_weaving'; data = json.loads((case/'comparison.json').read_text())
    old = case/'chatscene_direct/render/result.json'
    if old.exists() and 'time-out' in json.loads(old.read_text()).get('error',''):
        code = case/'chatscene_direct/scenario.scenic'
        before = code.read_bytes()
        rc = command([SCENIC_PY,'-m','agentic.baselines.chatscene_render',code,'--out',
                      code.parent/'render_recovery','--tm-port','8017'], code.parent/'render_recovery.log',1200)
        assert code.read_bytes() == before
        data['chatscene'][0]['render_recovery_returncode'] = rc
        data['chatscene'][0]['render_recovery_note'] = 'Identical code and seed; initial connection timeout retained.'
        save(case/'comparison.json',data)
    for name in ('lead_braking', 'pedestrian_cross_stop'):
        case = root/name; data = json.loads((case/'comparison.json').read_text())
        error = data.get('ours',{}).get('error','')
        if not ('not reachable' in error or 'Connection refused' in error):
            continue
        out = case/'ours_recovery'; out.mkdir(exist_ok=False)
        cfg = load_config(root/'config.json')
        trace = case/'ours/llm_trace.jsonl'; records = [json.loads(l) for l in trace.read_text().splitlines()]
        shutil.copy2(trace,out/'llm_trace.jsonl')
        llm = ReplayPrefix(cfg.llm_url,cfg.llm_model,timeout=cfg.llm_timeout_s,
                           trace_path=out/'llm_trace.jsonl',records=records)
        llm.attempts = data['ours_usage']['calls']
        completed = []
        for p in sorted((case/'ours/render_attempts').glob('*/result.json')):
            result = json.loads(p.read_text())
            if result['ok']: completed.append(result)
        renderer = ReplayRenders(out, completed=completed)
        renderer.attempts = data['ours_usage']['renders']
        original = data['ours']; original_usage = data['ours_usage']
        data['ours'] = Run(load_spec(case/'spec.json'),cfg,llm,out,renderer=renderer,
                           log=lambda msg: print(name,'recovery',msg,flush=True)).run()
        data['infrastructure_interrupted_ours'] = original
        data['infrastructure_interrupted_ours_usage'] = original_usage
        data['ours_usage'] = {'calls':llm.attempts,'prompt_tokens':llm.input_tokens,
                              'completion_tokens':llm.output_tokens,'renders':renderer.attempts,
                              'note':'Includes original failed attempt and LLM usage; saved answers replayed without new requests.'}
        save(case/'comparison.json',data)
    save(root/'results.json',[json.loads((root/c/'comparison.json').read_text()) for c in
                             ['lead_braking','cyclist_weaving','pedestrian_cross_stop']])
    save(root/'recovery_finished.json',{'finished':True})


if __name__ == '__main__': main()
