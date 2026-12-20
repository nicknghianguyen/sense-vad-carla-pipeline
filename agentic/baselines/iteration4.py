"""Iteration 4: iteration 3 + the auditor's judge told that the measured track checks decide motion/timing rules.

Iteration 3 (runs/comparison_3cases_iteration3_20261215): braking and cyclist rounds 0-1 passed every measured check
but the VLM vetoed them (observer: stopped car "driving", riding cyclist "standing"), and its feedback broke round 2.
Same specs, seed, model, contracts, ceilings and evidence as iteration 3. The codecheck rules for su.unit2d / walk
(added after the iteration-3 batch) are active here for the first time.
  python3 -m agentic.baselines.iteration4 runs/comparison_3cases_iteration4_<date> [--prepare-only]
"""
import argparse
import json
import shutil
from pathlib import Path

from agentic.baselines import iteration3
from agentic.baselines.comparison_batch import save
from agentic.config import load_config, REPO

ITER3 = REPO / 'runs/comparison_3cases_iteration3_20261215'
CHANGES = iteration3.CHANGES + [
    'auditor judge (cfg.judge_uses_checks): measured track checks are the evidence for motion, speed, braking, stops, '
    'weaving, durations and lane position; the blind observer for actor type, position, visibility and realism; a '
    'FAILING check still forces fail; the nominal-twin call also sees the nominal checks',
    'codecheck: su.unit2d with non-Location arguments and walk() with a constant direction are static errors '
    '(the three iteration-3 pedestrian render crashes)',
]


def prepare(root):
    if (root / 'protocol.json').exists():
        return
    iteration3.prepare(root, iteration3.REPO / 'runs/comparison_3cases_20261214')
    protocol = json.loads((root / 'protocol.json').read_text())
    protocol.update(iteration=4, changes=CHANGES, previous=protocol['previous'] + [str(ITER3)],
                    purpose='development rerun of known failures, not held-out evaluation')
    for name in iteration3.CONTRACTS:
        cfg = load_config(root / name / 'config.json'); cfg.judge_uses_checks = True
        save(root / name / 'config.json', cfg.to_json())
    save(root / 'protocol.json', protocol)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--cases', nargs='*', default=list(iteration3.CONTRACTS))
    args = p.parse_args()
    root = args.root.resolve(); root.mkdir(parents=True, exist_ok=True); prepare(root)
    if not args.prepare_only:
        iteration3.run_cases(root, args.cases)


if __name__ == '__main__':
    main()
