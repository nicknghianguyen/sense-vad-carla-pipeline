"""Iteration 4: iteration 3 + the auditor's judge told that the measured track checks decide motion/timing rules.

Iteration 3 (runs/comparison_3cases_iteration3_20261215): braking and cyclist rounds 0-1 passed every measured check
but the VLM vetoed them (observer: stopped car "driving", riding cyclist "standing"), and its feedback broke round 2.
Same specs, seed, model, contracts, ceilings and evidence as iteration 3. The codecheck rules for su.unit2d / walk
(added after the iteration-3 batch) are active here for the first time.
  python3 -m agentic.baselines.iteration4 runs/comparison_3cases_iteration4_<date> [--prepare-only]
Iteration 4b (--generation-revision 4): + creator schema with placeholder checks (iteration 4 braking copied the
example check max_across_m >= 6 verbatim, which a braking car cannot pass).
Iteration 5 (--generation-revision 4 --iteration 5): + codecheck rules from the iteration-4/4b pedestrian failures.
Iteration 5b (--iteration 5b): + salvage of a malformed observer answer, twin judge trusts passing checks.
Iteration 5c (--generation-revision 5 --iteration 5c): + site-helper arity check, pedestrian lane-stop recipe.
Iteration 5d (--generation-revision 5 --iteration 5d): + cyclist nominal lateral_span_m <= 0.8 (was 0.7; user decision).
Iteration 5e (--generation-revision 5 --iteration 5e): + lateral metrics measured about a quadratic, not a straight line.
Iteration 5f (--generation-revision 5 --iteration 5f): + rules fully measured by contract checks are decided by them.
Iteration 5g (--generation-revision 5 --iteration 5g): + one-frame position jump (teleport) gate.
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


CHANGES_4B = ['generation revision 4: the creator schema example shows placeholder checks instead of the copyable '
              'max_across_m >= 6 / <= 1.5 pair (iteration 4 braking copied it verbatim)']


CHANGES_5 = ['codecheck: undefined local names (NameError), attributes of a ctx = self.ctx alias, ALLOW_STREET passed as '
             'a call argument, and a missing ALLOW_STREET = True when an anomaly check needs a person in the road '
             '(iteration 4/4b: every pedestrian render lacked it and kit\'s sidewalk guard stopped the walker at the '
             'road edge)']


CHANGES_5B = ['auditor: the observer answer is salvaged when it holds every {"id": ...} entry but malformed JSON '
              '(iteration 5 cyclist: the same broken answer three times at temperature 0 aborted the case)',
              'auditor twin call: where an observation disagrees with a PASSING check about position or motion, the '
              'check is right (iteration 5 pedestrian: a twin measured 100% on the sidewalk was rejected as crossing)']


CHANGES_5C = ['codecheck: site helpers called with the wrong number of arguments (iteration 5b: s.along(a, d))',
              'generation revision 5: pedestrian lane-stop recipe (development leakage from iterations 4-5b on this '
              'same prompt; built from the one generated scene that passed, iteration 5 round 1)']


CHANGES_5D = ['contract (user decision 2026-12-20): cyclist nominal lateral_span_m <= 0.8 m instead of <= 0.7 m; '
              'iteration 5b twins of a straight ride measured 0.72-0.73 m (first read as bicycle steering drift; iteration 5e shows it was the road bend), the anomaly '
              'still needs >= 1.0 m']


CHANGES_5E = ['evaluator: lateral_span_m / lateral_reversals measured about a quadratic fitted to the path instead of a '
              'straight line (iteration 5d: a 12 deg road bend read as 0.93 m for a nominal ride 0.09 m off the CARLA '
              'lane centre; the iteration 5b 0.73 m twins measure 0.35 m)']


CHANGES_5F = ['auditor (cfg.rule_checks): a spec rule fully measured by the hand-authored contract checks is decided by '
              'them, not by the judge; rule_compliance is then 5 x the share of passing rules (iteration 5e: every '
              'cyclist check passed, the judge failed the weaving rule because the observer read a small rider in a '
              'palm-tree shadow as "falling off a motorcycle"; frames show an upright rider). Visibility, realism and '
              'actor-type judgements and all nominal rules stay with the judge',
              'codecheck: a string reaching blueprint_library().find() directly or through a variable must be a '
              'blueprint id (iteration 5e: self.bike_id = \'bike_bicycle_01\' crashed two renders)']

CHANGES_5G = ['gate (cfg.jump_ratio = 3): a tracked actor other than the ego that moves faster than max(8 m/s, 3 x its '
              '95th-percentile speed) in one frame after the trigger fails the clip (anomaly) or the twin (nominal) '
              '(iteration 5f braking was accepted with a 0.78 m set_transform jump at the brake onset; 5 failed rounds '
              'of iterations 4-5 jumped 150-318 m/s)']

# Which anomaly rule (spec order: A1, A2, ...) each contract fully measures. Visibility rules (A3) are not listed:
# the judge and the visible_s gate decide them; nominal rules mention "steady speed", which no check measures.
RULE_CHECKS = {
    'lead_braking': {'A1': ['is_passenger_car', 'ahead_same_lane_at_onset', 'xy_max_speed'],
                     'A2': ['stop_after_motion_s', 'braking_time_s']},
    'cyclist_weaving': {'A1': ['is_bicycle', 'ahead_same_lane_at_onset', 'forward_progress_m'],
                        'A2': ['forward_progress_m', 'lateral_span_m', 'lateral_reversals']},
    'pedestrian_cross_stop': {'A2': ['starts_on_sidewalk', 'stopped_in_driving_lane_s']},
}


def prepare(root, revision=3, iteration=None):
    if (root / 'protocol.json').exists():
        return
    iteration3.prepare(root, iteration3.REPO / 'runs/comparison_3cases_20261214')
    protocol = json.loads((root / 'protocol.json').read_text())
    protocol.update(iteration=iteration or ('4b' if revision >= 4 else 4),
                    changes=CHANGES + (CHANGES_4B if revision >= 4 else []) + (CHANGES_5 if iteration in ('5', '5b', '5c', '5d', '5e', '5f', '5g') else [])
                    + (CHANGES_5B if iteration in ('5b', '5c', '5d', '5e', '5f', '5g') else []) + (CHANGES_5C if iteration in ('5c', '5d', '5e', '5f', '5g') else [])
                    + (CHANGES_5D if iteration in ('5d', '5e', '5f', '5g') else [])
                    + (CHANGES_5E if iteration in ('5e', '5f', '5g') else [])
                    + (CHANGES_5F if iteration in ('5f', '5g') else []) + (CHANGES_5G if iteration == '5g' else []), previous=protocol['previous'] + [str(ITER3)],
                    purpose='development rerun of known failures, not held-out evaluation')
    for name in iteration3.CONTRACTS:
        cfg = load_config(root / name / 'config.json'); cfg.judge_uses_checks = True
        cfg.generation_revision = revision
        if iteration in ('5f', '5g'):
            cfg.rule_checks = RULE_CHECKS[name]
        if iteration == '5g':
            cfg.jump_ratio = 3.0
        if iteration in ('5d', '5e', '5f', '5g') and name == 'cyclist_weaving':
            for c in cfg.required_checks:
                if c['metric'] == 'lateral_span_m' and c['variant'] == 'nominal' and c['op'] == '<=':
                    c['value'] = .8
        save(root / name / 'config.json', cfg.to_json())
    save(root / 'protocol.json', protocol)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--cases', nargs='*', default=list(iteration3.CONTRACTS))
    p.add_argument('--generation-revision', type=int, default=3)
    p.add_argument('--iteration', choices=['5', '5b', '5c', '5d', '5e', '5f', '5g'], help='protocol label for later reruns with the same driver')
    args = p.parse_args()
    root = args.root.resolve(); root.mkdir(parents=True, exist_ok=True)
    prepare(root, args.generation_revision, args.iteration)
    if not args.prepare_only:
        iteration3.run_cases(root, args.cases)


if __name__ == '__main__':
    main()
