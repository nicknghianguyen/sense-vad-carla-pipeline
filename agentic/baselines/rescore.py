"""Diagnostic: re-evaluate saved renders of an earlier run with the CURRENT evaluator (no LLM, no CARLA).

Reads every <case>/<run>/idea_*/round_*/out/*/anomaly_000 clip, applies the given contract checks and the
programmatic gates, and prints old vs new track-check results. It never changes the earlier run's files.
  python3 -m agentic.baselines.rescore runs/comparison_3cases_iteration2_20261215 --contracts 3 [--json out.json]
"""
import argparse
import json
from pathlib import Path

from agentic import evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--contracts', type=int, default=3, choices=(2, 3))
    ap.add_argument('--cctv-max-dist', type=float, default=40.0)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    if a.contracts == 3:
        from agentic.baselines.iteration3 import CONTRACTS
    else:
        from agentic.baselines.iteration2 import CONTRACTS
    evidence.CCTV_MAX_DIST = a.cctv_max_dist
    rows = []
    for case, contract in CONTRACTS.items():
        for labels in sorted((a.root / case).glob('*/idea_*/round_*/out/*/anomaly_000/labels.json')):
            rdir = labels.parents[3]
            L = evidence.load_labels(labels.parent)
            idea = json.loads((rdir.parent / 'idea.json').read_text())
            role = evidence.pick_role(L, idea['main_role'])
            req = [dict(c, role=role) for c in contract]
            checks = evidence.eval_checks(L, req, 'anomaly', 'cctv')
            m = evidence.metrics(L, role, ['cctv'])
            old = json.loads((rdir / 'metrics.json').read_text()) if (rdir / 'metrics.json').exists() else {}
            row = {'clip': str(rdir.relative_to(a.root)), 'role': role,
                   'labelled': m.get('anomaly_start_frame') is not None,
                   'cctv_visible_s': (m.get('cctv') or {}).get('visible_s'),
                   'old_track_checks': sorted(set(old.get('track_checks', []))),
                   'new_track_checks': [c['message'] + (' PASS' if c['ok'] else ' FAIL') for c in checks]}
            rows.append(row)
            print(f"\n{row['clip']}  labelled={row['labelled']} cctv_visible_s={row['cctv_visible_s']}")
            for x in row['new_track_checks']:
                print('   ', x)
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
