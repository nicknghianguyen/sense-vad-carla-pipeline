"""CLI.

  python3 -m agentic run agentic/specs/loitering_car.json            # full loop (LLM server + CARLA server)
  python3 -m agentic ideas agentic/specs/loitering_car.json          # creator only (LLM server)
  python3 -m agentic synth agentic/specs/loitering_car.json          # creator + synthesizer + static check
  python3 -m agentic audit agentic/specs/x.json <clip_dir> --idea idea.json   # audit an existing clip
  python3 -m agentic check <scene.py>                                 # static check only
  python3 -m agentic ping                                             # LLM + CARLA reachability
"""
import argparse
import json
import sys
from pathlib import Path

from . import codecheck, render as R
from .agents import Auditor, SceneCreator, SceneSynthesizer
from .config import load_config
from .llm import ChatLLM, user_message
from .orchestrator import Run
from .spec import load_spec


def main():
    ap = argparse.ArgumentParser(prog='agentic', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'ideas', 'synth', 'audit', 'check', 'ping'])
    ap.add_argument('target', nargs='?', help='spec JSON (run/ideas/synth/audit) or scene .py (check)')
    ap.add_argument('clip', nargs='?', help='audit: clip folder (<label>/<variant>_NNN)')
    ap.add_argument('--config', help='JSON overrides for agentic/config.py')
    ap.add_argument('--out', help='run folder (default runs/<stamp>_<title>)')
    ap.add_argument('--idea', help='audit: idea JSON (from a run folder)')
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.cmd == 'check':
        errs = codecheck.check(Path(a.target).read_text())
        print('\n'.join(errs) or 'OK')
        sys.exit(1 if errs else 0)

    out = Path(a.out) if a.out else None
    trace = (out or Path('.')) / 'llm_trace.jsonl' if a.cmd != 'run' else None
    llm = ChatLLM(cfg.llm_url, cfg.llm_model, cfg.llm_timeout_s, trace)

    if a.cmd == 'ping':
        try:
            print('LLM:', llm.chat([user_message('Reply with the single word: ready')], 0.0, 16, tag='ping').strip())
        except Exception as e:
            print('LLM: unreachable -', e)
        print('CARLA:', 'reachable' if R.server_alive(cfg) else f'not reachable at {cfg.host}:{cfg.port}')
        print('CARLA python:', cfg.carla_python, '| CARLA_ROOT:', cfg.carla_root or '(unset)')
        return

    spec = load_spec(a.target)
    if a.cmd == 'ideas':
        print(json.dumps(SceneCreator(llm, cfg).propose(spec), indent=1))
    elif a.cmd == 'synth':
        idea = SceneCreator(llm, cfg).propose(spec)[0]
        synth = SceneSynthesizer(llm, cfg)
        code = synth.write(spec, idea)
        for k in range(cfg.max_repairs + 1):
            errs = codecheck.check(code, idea['name'])
            print(f'--- static check {k}: {len(errs)} problems', *errs, sep='\n')
            if not errs or k == cfg.max_repairs:
                break
            code = synth.repair(spec, idea, code, '\n'.join(errs))
        dst = (out or Path('.')) / f'{idea["name"]}.py'
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(code)
        print('wrote', dst)
    elif a.cmd == 'audit':
        from . import evidence
        idea = json.loads(Path(a.idea).read_text()) if a.idea else {'anomaly_story': spec.title, 'nominal_story': '',
                                                                      'main_role': ''}
        L = evidence.load_labels(a.clip)
        role = evidence.pick_role(L, idea.get('main_role'))
        idea['main_role'] = role
        m = evidence.metrics(L, role, spec.views)
        shots = []
        for v in spec.views:
            idx = evidence.sample_frames(L, role, v, cfg.frames_per_clip)
            for f, p in evidence.extract(Path(a.clip) / v / 'video.mp4', idx, (out or Path(a.clip)) / 'audit_frames',
                                         cfg.frame_width, v):
                shots.append((evidence.frame_caption(L, f, role, v), p))
        print(json.dumps(Auditor(llm, cfg).audit(spec, idea, m, shots), indent=1))
    elif a.cmd == 'run':
        audit_llm = ChatLLM(cfg.auditor_url, cfg.llm_model, cfg.llm_timeout_s) if cfg.auditor_url else None
        run = Run(spec, cfg, llm, out, audit_llm=audit_llm)
        llm.trace_path = run.dir / 'llm_trace.jsonl'
        if audit_llm:
            audit_llm.trace_path = run.dir / 'llm_trace_auditor.jsonl'
        res = run.run()
        print(json.dumps({k: v for k, v in res.items() if k != 'history'}, indent=1, default=str))
        sys.exit(0 if res.get('accepted') else 2)


if __name__ == '__main__':
    main()
