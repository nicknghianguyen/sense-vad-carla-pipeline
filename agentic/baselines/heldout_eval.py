"""Score a held-out run (agentic.baselines.heldout_batch) with the hidden contracts. Read-only on the attempts.

  python3 -m agentic.baselines.heldout_eval runs/heldout_<date> [--no-probe]

For every case:
  ours       accepted?  hidden contract on the accepted anomaly clip; on its nominal twin (should FAIL: the contract
             must separate the pair); and on every rendered anomaly attempt (best attempt, for reference)
  chatscene  per retrieval mode: generated / compiled / rendered to the end; hidden contract on its tracks
Success = ours: accepted AND the accepted anomaly passes the contract. ChatScene: either mode's render passes.
ChatScene tracks get map ground truth by running road_probe.py (with --load-map) on a converted labels.json in
<mode>/eval/; needs the CARLA server, so run it only when no render is running.
Writes <root>/heldout_scores.json and <root>/heldout_scores.md.
"""
import argparse
import json
import subprocess
from pathlib import Path

from agentic import evidence
from agentic.config import load_config
from agentic.heldout import evaluate as E

JUMP_RATIO = 3.0       # same rule as the pipeline's jump gate (evidence.track_jumps), applied to BOTH methods


def jumps(L):
    return [f'{r} {v} m/s at frame {i}' for r, v, i in evidence.track_jumps(L, JUMP_RATIO)]
from agentic.heldout import specs as HS


def probe_chatscene(cfg, render):
    ev = render.parent / 'eval'
    ev.mkdir(exist_ok=True)
    L = E.labels_chatscene(render)
    L.pop('road_probe', None)
    (ev / 'labels.json').write_text(json.dumps(L))
    if (ev / 'road_probe.json').exists() or not L['tracks'] or not L.get('town'):
        return
    r = subprocess.run([cfg.carla_python, str(Path(E.__file__).parents[1] / 'road_probe.py'), str(ev), '--load-map',
                        '--host', cfg.host, '--port', str(cfg.port)], capture_output=True, text=True, timeout=600)
    (ev / 'probe.log').write_text(r.stdout + r.stderr)


def short(s):
    return {k: s[k] for k in ('pass', 'n_ok', 'n', 'binding', 'checks', 'reason') if k in s}


def score_case(root, name, cfg, probe, chatscene_from=None):
    case, spec = root / name, HS.CASES[name]
    comp = json.loads((case / 'comparison.json').read_text()) if (case / 'comparison.json').exists() else {}
    row = {'case': name, 'source': spec['source'], 'analog': spec['analog'], 'finished': 'ours_usage' in comp}
    # ---- ChatScene ----
    cs = []
    for mode in ('direct', 'llm'):
        d = case / f'chatscene_{mode}'
        entry = next((e for e in comp.get('chatscene', []) if e.get('mode') == mode), {})
        out = {'mode': mode, 'generated': entry.get('generation_returncode') == 0,
               'compiled': entry.get('compile_returncode') == 0, 'rendered_to_end': False, 'contract': None}
        render = d / 'render'
        if (render / 'tracks.json').exists():
            res = json.loads((render / 'result.json').read_text()) if (render / 'result.json').exists() else {}
            out['render_status'] = res.get('status')
            out['render_error'] = res.get('error')
            out['frames'] = res.get('recorded_states')
            out['rendered_to_end'] = res.get('status') == 'completed'
            if probe:
                probe_chatscene(cfg, render)
            Lc = E.labels_chatscene(render)
            out['contract'] = short(E.score(Lc, spec))
            out['jumps'] = jumps(Lc)
        cs.append(out)
    row['chatscene'] = cs
    row['chatscene_success'] = any(c['contract'] and c['contract']['pass'] for c in cs)
    row['chatscene_success_clean'] = any(c['contract'] and c['contract']['pass'] and not c.get('jumps') for c in cs)
    # ---- ours ----
    o = comp.get('ours') or {}
    ours = {'accepted': bool(o.get('accepted')), 'error': o.get('error'), 'usage': comp.get('ours_usage')}
    if o.get('accepted'):
        a, n = (Path(c) for c in o['clips'])
        La = E.labels_ours(a)
        ours['contract_anomaly'] = short(E.score(La, spec))
        ours['jumps_anomaly'] = jumps(La)
        ours['contract_nominal'] = short(E.score(E.labels_ours(n), spec))
    attempts = []
    for lab in sorted((case / 'ours').glob('idea_*/round_*/out/*/anomaly_000/labels.json')):
        La = E.labels_ours(lab.parent)
        s = E.score(La, spec)
        attempts.append({'clip': str(lab.parent.relative_to(root)), 'pass': s['pass'], 'n_ok': s['n_ok'], 'n': s['n'],
                         'jumps': jumps(La)})
    ours['attempts'] = attempts
    ours['any_attempt_passes'] = any(x['pass'] for x in attempts)
    ours['any_attempt_passes_clean'] = any(x['pass'] and not x['jumps'] for x in attempts)
    row['ours'] = ours
    row['ours_success'] = ours['accepted'] and ours.get('contract_anomaly', {}).get('pass', False)
    row['ours_success_clean'] = row['ours_success'] and not ours.get('jumps_anomaly')
    row['ours_twin_separates'] = ours['accepted'] and not ours.get('contract_nominal', {}).get('pass', True)
    return row


def table(rows):
    yes = lambda b: 'yes' if b else 'no'
    lines = ['| Case | Source | Library analog | ChatScene (direct / llm) | ChatScene success | Ours accepted | '
             'Ours contract | Twin separates | Ours success | Ours: any attempt meets contract (no jumps) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        cs = ' / '.join(
            ('rendered' if c['rendered_to_end'] else ('render error' if c.get('render_status') else
             ('compile error' if c['generated'] and not c['compiled'] else
              ('no scenario' if not c['generated'] else 'not rendered'))))
            + (f" {c['contract']['n_ok']}/{c['contract']['n']}" if c['contract'] else '') for c in r['chatscene'])
        oc = r['ours'].get('contract_anomaly')
        lines.append(f"| {r['case']} | {r['source']} | {yes(r['analog'])} | {cs} | {yes(r['chatscene_success'])} | "
                     f"{yes(r['ours']['accepted'])} | {(str(oc['n_ok']) + '/' + str(oc['n'])) if oc else '-'} | "
                     f"{yes(r['ours_twin_separates']) if r['ours']['accepted'] else '-'} | {yes(r['ours_success'])} | "
                     f"{yes(r['ours']['any_attempt_passes'])} ({yes(r['ours']['any_attempt_passes_clean'])}) |")
    done = [r for r in rows if r['finished']]
    held = [r for r in done if not r['analog']]
    s = lambda rs, k: f"{sum(r[k] for r in rs)}/{len(rs)}"
    lines += ['', f"Finished cases: {len(done)}. Success (contract met): ChatScene {s(done, 'chatscene_success')}, "
              f"ours {s(done, 'ours_success')}. Without library-analog cases: ChatScene "
              f"{s(held, 'chatscene_success')}, ours {s(held, 'ours_success')}.",
              f"Success with no teleport jumps: ChatScene {s(done, 'chatscene_success_clean')}, ours "
              f"{s(done, 'ours_success_clean')}."]
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--no-probe', action='store_true', help='skip map probing of ChatScene tracks (no CARLA needed)')
    a = ap.parse_args()
    root = a.root.resolve()
    global HS
    proto = json.loads((root / 'protocol.json').read_text()) if (root / 'protocol.json').exists() else {}
    if proto.get('spec_set') == 'specs_b.py':
        from agentic.heldout import specs_b as HS_B
        HS = HS_B
    cfg = load_config(root / 'config.json')
    rows = [score_case(root, n, cfg, not a.no_probe) for n in HS.CASES if (root / n).exists()]
    (root / 'heldout_scores.json').write_text(json.dumps(rows, indent=1, default=str))
    md = table(rows)
    (root / 'heldout_scores.md').write_text(md + '\n')
    print(md)


if __name__ == '__main__':
    main()
