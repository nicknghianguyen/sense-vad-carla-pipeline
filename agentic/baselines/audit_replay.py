"""Diagnostic: re-run ONLY the auditor (anomaly clip, blind observer + judge) on saved renders with config overrides.

No rendering, no scene generation; the saved runs are read only. Frames are re-extracted into --out. Used to test
an auditor change against clips whose behaviour was verified from trajectories and inspected frames.
  python3 -m agentic.baselines.audit_replay --out <scratch> --set observer_motion=true zoom_strip_s=0.5 -- <round_dir> ...
"""
import argparse
import json
from pathlib import Path

from agentic import evidence
from agentic.config import load_config
from agentic.llm import ChatLLM
from agentic.orchestrator import Run
from agentic.spec import load_spec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('rounds', nargs='+', type=Path, help='<case>/<run>/idea_k/round_r directories')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--set', nargs='*', default=[], help='config overrides key=json_value')
    a = ap.parse_args()
    rows = []
    for rdir in a.rounds:
        rdir = rdir.resolve()
        case = rdir.parents[2]                      # <case>/<run>/idea_k/round_r -> <case>
        cfg = load_config(case / 'config.json')
        for kv in a.set:
            k, v = kv.split('=', 1)
            setattr(cfg, k, json.loads(v))
        idea = json.loads((rdir.parent / 'idea.json').read_text())
        clip = next((rdir / 'out').glob('*/anomaly_000'))
        tag = '_'.join(rdir.parts[-5:]).replace('/', '_')
        out = a.out / tag
        out.mkdir(parents=True, exist_ok=True)
        llm = ChatLLM(cfg.llm_url, cfg.llm_model, timeout=cfg.llm_timeout_s, trace_path=out / 'llm_trace.jsonl')
        run = Run(load_spec(case / 'spec.json'), cfg, llm, out_dir=out / 'run')
        L, metrics, shots, checks = run.collect(idea, clip, out, 'anomaly')
        audit = run.audit(idea, metrics, shots, checks=checks)
        (out / 'audit.json').write_text(json.dumps(audit, indent=1))
        old = json.loads((rdir / 'audit.json').read_text())
        row = {'round': str(rdir), 'old_verdict': old.get('verdict'), 'old_mean': old.get('mean_score'),
               'new_verdict': audit.get('verdict'), 'new_mean': audit.get('mean_score'),
               'checks_failed': [c['message'] for c in checks if not c['ok']],
               'observer': [(d.get('motion'), d.get('doing')) for d in audit.get('blind_descriptions', [])]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    (a.out / 'replay.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
