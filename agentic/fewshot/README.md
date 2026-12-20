# Few-shot library

Examples the agents see in their prompts (`use_fewshot: true` in the config). Only verified material goes here.

| Folder / file | Agent | What | Verified by |
|---|---|---|---|
| `snippets/*.md` | synthesizer | short code patterns, picked by whole-word keywords in the idea + spec (`keywords: *` = always included) | every `kit.` / `su.` / `s.` name exists (`tests/test_offline.py`); the crossing, block-end and idle patterns rendered on all 5 sites, both twins (`verify/snippet_cross_check.py`, map probe) |
| `ideas/*.json` | creator | complete ideas with track checks, from hand-written scenes | `verified` field: every check evaluated on rendered clips (seeds 0 and 2, CCTV, CARLA 0.9.12); the field is stripped from the prompt |
| `feedback.json` | feedback | symptom -> diagnosis -> instructions, from failures observed in agentic runs | each case was diagnosed by hand from the run's frames, tracks and code |
| `verify/` | none | scenes that test the snippets; never shown to an agent | |

## Holding out examples (fair evaluation)
`fewshot_holdout` (config) removes every item whose name, `task` or `source` matches, e.g. to test on jaywalking:
```json
{"fewshot_holdout": ["jaywalking"]}                                        // drop the feedback cases taken from jaywalking runs
{"fewshot_holdout": ["jaywalking", "street_crossing", "cross_road"]}       // strict: also the crossing idea and pattern
```
| Item | task / name |
|---|---|
| `feedback.json` (all 4 cases) | `jaywalking` (they come from the jaywalking runs 3-7) |
| `ideas/vehicle_pedestrian_collision.json` | `street_crossing` |
| `ideas/unattended_bag.json`, `ideas/bag_theft.json` | `unattended_object`, `theft` |
| `snippets/cross_road.md` | `cross_road` |

## Known issue found while verifying
`vehicle_pedestrian_collision` seed 2 (Town02) **nominal** twin on CARLA 0.9.12: the pedestrian stops in the road and
is knocked down (`max_drop_m` 0.87 m; frames 700 / 830 of the CCTV video). Not fixed here (hand-written scene;
not checked on 0.9.16).
