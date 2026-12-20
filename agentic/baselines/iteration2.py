"""Rerun our pipeline on the frozen three pilot specs, with opt-in generation v2.

Evaluator-owned task contracts are development annotations, not LLM discoveries.
No generated scene is edited by this harness. ChatScene is never run or changed.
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
from agentic.config import load_config, REPO
from agentic.orchestrator import Run
from agentic.spec import load_spec


def check(metric, op, value, variant='anomaly'):
    return dict(metric=metric,role='$main',op=op,value=value,variant=variant)


CONTRACTS = {
    'lead_braking': [check('is_passenger_car','==',1),check('ahead_same_lane_at_trigger','==',1),
        check('xy_max_speed','>=',2),check('stop_after_motion_s','>=',3),check('braking_time_s','<=',1.5),
        check('xy_max_speed','>=',2,'nominal'),check('stop_after_motion_s','<=',.5,'nominal')],
    'cyclist_weaving': [check('is_bicycle','==',1),check('ahead_same_lane_at_trigger','==',1),
        check('forward_progress_m','>=',5),check('lateral_span_m','>=',1),check('lateral_reversals','>=',2),
        check('is_bicycle','==',1,'nominal'),check('forward_progress_m','>=',5,'nominal'),
        check('lateral_span_m','<=',.7,'nominal')],
    'pedestrian_cross_stop': [check('starts_on_sidewalk','==',1),check('stopped_in_driving_lane_s','>=',3),
        check('starts_on_sidewalk','==',1,'nominal'),check('sidewalk_share','>=',.95,'nominal'),
        check('in_road_s','<=',.1,'nominal')],
}


def prepare(root, previous):
    if (root/'protocol.json').exists():
        return
    protocol = {'iteration':2,'purpose':'development rerun of known failures, not held-out evaluation',
                'previous':str(previous),'model':'gemma-4-12b-it-Q4_K_M',
                'snapshot':'fc034cfff751157913579611efad8462ac1be606',
                'limits':{'calls':12,'completion_tokens':12000,'renders':4},
                'input_tokens':'reported, not capped; no equal-total-cost claim',
                'contracts':'hand-authored from the unchanged user requirements; independent of creator output',
                'manual_scene_edits':False,'chatscene':'reuse frozen iteration-1 results, no edits or new calls',
                'cases':list(CONTRACTS),'changes':['typed API guidance','goal-specific endpoint guidance',
                    'one concrete idea per generation','required trajectory/type checks','final audit is mandatory',
                    'observation-only actor manifest and ego lane probe'], 'spec_sha256':{}}
    for name,checks in CONTRACTS.items():
        case=root/name;case.mkdir()
        for f in ('spec.json','description.txt'):shutil.copy2(previous/name/f,case/f)
        cfg=load_config(previous/'config.json');cfg.generation_revision=2;cfg.required_checks=checks
        cfg.tm_port=8017;cfg.max_ideas=1;cfg.max_iterations=3;cfg.max_repairs=2
        cfg.audit_when_gates_fail=False   # don't spend VLM calls on an already disproved motion contract
        cfg.extra_render_args=list(cfg.extra_render_args)+['--actor-manifest']
        save(case/'config.json',cfg.to_json())
        protocol['spec_sha256'][name]=hashlib.sha256((case/'spec.json').read_bytes()).hexdigest()
    snapshot=root/'source_snapshot';hashes={}
    files=list((REPO/'agentic').rglob('*.py'))+list((REPO/'agentic/fewshot').rglob('*.md'))+list((REPO/'agentic/fewshot').rglob('*.json'))
    files += [REPO/'scenes'/f for f in ('kit.py','scene_utils.py','extras.py')]
    for p in sorted(files):
        rel=p.relative_to(REPO);q=snapshot/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
        hashes[str(rel)]=hashlib.sha256(p.read_bytes()).hexdigest()
    save(root/'source_sha256.json',hashes);save(root/'protocol.json',protocol)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--previous',type=Path,default=REPO/'runs/comparison_3cases_20261214')
    p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=True);prepare(root,args.previous.resolve())
    if args.prepare_only:return
    if (root/'batch_started.json').exists():raise SystemExit('Existing batch: refusing overwrite')
    save(root/'batch_started.json',{'pid':os.getpid(),'time':time.time()})
    results=[]
    for name in CONTRACTS:
        case=root/name;cfg=load_config(case/'config.json');out=case/'ours';out.mkdir(exist_ok=False)
        llm=BoundedLLM(cfg.llm_url,cfg.llm_model,timeout=cfg.llm_timeout_s,trace_path=out/'llm_trace.jsonl')
        renderer=BoundedRenderer(out);started=time.monotonic()
        try:
            result=Run(load_spec(case/'spec.json'),cfg,llm,out,renderer=renderer,
                       log=lambda msg:print(name,msg,flush=True)).run()
        except Exception as exc:
            (out/'exception.txt').write_text(traceback.format_exc());result={'accepted':False,'error':repr(exc)}
        result.update(case=name,usage={'calls':llm.attempts,'prompt_tokens':llm.input_tokens,
            'completion_tokens':llm.output_tokens,'renders':renderer.attempts},wall_s=round(time.monotonic()-started,2))
        save(case/'result.json',result);results.append(result);save(root/'results.json',results)
    save(root/'batch_finished.json',{'time':time.time()})


if __name__=='__main__':main()
