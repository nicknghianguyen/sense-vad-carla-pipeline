"""Recover model-service interruptions without resetting the iteration-2 budget.

An in-flight request without usage is charged its full requested output allowance.
Only completed answers are replayed; failed original artifacts remain untouched.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from agentic.baselines.comparison_batch import BoundedRenderer, save
from agentic.baselines.comparison_recover import ReplayPrefix
from agentic.baselines.iteration2 import CONTRACTS
from agentic.config import load_config
from agentic.orchestrator import Run
from agentic.spec import load_spec


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('root',type=Path);a=ap.parse_args();root=a.root.resolve()
    assert (root/'batch_finished.json').exists()
    assert not (root/'recovery_started.json').exists()
    save(root/'recovery_started.json',{'time':time.time(),'reason':'inherited model service exited with SIGTERM 143'})
    for name in ('cyclist_weaving','pedestrian_cross_stop'):
        case=root/name;original=json.loads((case/'result.json').read_text())
        assert original.get('usage',{}).get('renders') == 0
        error=original.get('error','')
        assert 'Remote end closed' in error or 'Connection refused' in error
        out=case/'ours_recovery';out.mkdir(exist_ok=False)
        trace=case/'ours/llm_trace.jsonl';records=[json.loads(l) for l in trace.read_text().splitlines()] if trace.exists() else []
        if trace.exists():shutil.copy2(trace,out/'llm_trace.jsonl')
        cfg=load_config(case/'config.json')
        llm=ReplayPrefix(cfg.llm_url,cfg.llm_model,timeout=cfg.llm_timeout_s,
                          trace_path=out/'llm_trace.jsonl',records=records)
        llm.attempts=original['usage']['calls']
        reserved=min(cfg.synthesizer.max_tokens,12000-llm.output_tokens) if 'Remote end closed' in error else 0
        llm.output_tokens += reserved
        renderer=BoundedRenderer(out)
        result=Run(load_spec(case/'spec.json'),cfg,llm,out,renderer=renderer,
                   log=lambda msg:print(name,msg,flush=True)).run()
        result.update(case=name,usage={'calls':llm.attempts,'prompt_tokens_reported':llm.input_tokens,
            'completion_tokens_reported':llm.output_tokens-reserved,'completion_tokens_unreported_reserved':reserved,
            'completion_tokens_upper_bound':llm.output_tokens,'renders':renderer.attempts},
            original_infrastructure_result=original)
        save(case/'recovery_result.json',result)
    results=[]
    for name in CONTRACTS:
        p=root/name/'recovery_result.json'
        results.append(json.loads((p if p.exists() else root/name/'result.json').read_text()))
    save(root/'results.json',results);save(root/'recovery_finished.json',{'time':time.time()})


if __name__=='__main__':main()
