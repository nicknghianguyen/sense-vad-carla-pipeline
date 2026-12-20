# Agentic pipeline: iteration 2

This is a development iteration on the three failures saved in
`runs/comparison_3cases_20261214`. The new experiment is
`runs/comparison_3cases_iteration2_20261215`. The original prompts, artifacts and
ChatScene outputs remain unchanged. No generated iteration-2 scene is manually
edited; the existing generation/repair loop runs under its original ceilings.

## What failed in iteration 1

| Failure | Cause in the recorded artifacts | Iteration-2 change |
|---|---|---|
| Braking scene crashed | Generated code accessed `Vector3D.rotation`; earlier draft used nonexistent `ctx.sim_dt`. Tick counts were also treated as seconds. | Pre-render checks for known invalid types; explicit typed API and time-unit guidance. |
| Cyclist never rendered | The model selected car IDs, spawned without vehicle ground clearance, invented `BlueprintLibrary.Blueprint`, and confused blueprint strings with objects. | Explicit bike IDs, `.find(id)` conversion, spawn clearance, forward heading, and an actor-type check using recorded blueprint IDs. |
| Pedestrian crossed instead of stopping | A whole-road example used `road_width` as the endpoint. The creator chose road occupancy/crossing checks, which did not test the requested hold. | Omit the whole-road snippet for stop requests; describe exclusive crossing/hold phases and the actual lane-centre endpoint. Required evaluator checks cannot be dropped by the creator. |
| Auditor passed the wrong pedestrian behavior | Sparse stills and road occupancy did not establish a three-second stop. Initial audit scored 4.75/5 despite only 0.156 s of stopping, outside a Driving lane. | Continuous position-derived stop duration, with Driving-lane map evidence. A VLM pass cannot override a failed check. |
| Final audit could be ignored | Acceptance combined nominal cleanliness with track checks but did not require the final audit verdict/score to pass. | Final verdict and score now participate in acceptance; explicit failed/unclear rule verdicts also reject. |
| Interrupted processes | Model/simulator/controller stopped during the first pilot; cause of SIGTERM is unknown. | Launch the simulator and batch in detached sessions, check readiness, preserve attempts and classify infrastructure separately. This does not establish the termination cause. |

## Measurement and generation

`agentic/motion_checks.py` computes speeds from XY trajectories, rather than
trusting the simulator velocity field for physics-disabled actors. Stop intervals
must be continuous and follow at least two metres of post-trigger displacement.
Missing frames break continuity. A stopped actor that never moved cannot satisfy
the motion-then-stop condition. Missing lane or actor-type evidence rejects the
corresponding check instead of silently passing.

Lateral span and reversals use the ego road trajectory, with 0.5 m reversal
hysteresis to suppress tiny fluctuations. This is a trajectory proxy and still
requires visual review; unusual ego routes or substantial curvature can affect it.

The new `--actor-manifest` render flag records tracked blueprint types only. It
does not introduce random draws, change positions, or alter rendering controls.
Without the flag the existing labels format is unchanged. The post-render map
probe now also records the ego lane so initial same-lane placement can be checked.

`generation_revision=2` enables typed API notes and motion-specific guidance.
The bounded experiment asks for one concrete idea at a time instead of paying for
three initial alternatives. Generation still produces full Python scenes; the
improvement is not a set of manually corrected experiment scripts.

## Evaluation protocol

The three specs are copied byte-for-byte from iteration 1. Both iterations use the
same Gemma Q4 checkpoint, seed 0, CARLA 0.9.12 environment and ceilings of 12 LLM
requests, 12,000 generated tokens and four render attempts per prompt. Input-token
usage is reported but is not capped or matched. This is **not equal-total-cost
evaluation**. Development, tests and smoke renders are outside inference budgets
and must be accounted for separately in any research comparison.

The mandatory checks in `agentic/baselines/iteration2.py` are **hand-authored
evaluation contracts** derived from these three requests. They are supplied to the
generator and independently enforced after rendering. They are not an automatic
natural-language-to-verifier contribution. Thresholds such as 2 m/s initial car
motion and 0.5 m lateral hysteresis are operational choices recorded before the
batch. Spatial, temporal, actor-identity and visibility criteria still need an
external review, especially the nearest-lane requirement and realism.

This iteration is tuned on known failures, uses existing related few-shot examples,
and has one seed per case. Improvement on it is development evidence, not held-out
generalization or proof of superiority over ChatScene. A later study must freeze
the improved system before evaluating new prompts/seeds. ChatScene's existing
failures are retained without any repair, resampling or additional calls here.

## Validation

Run `python3 -m unittest discover -s agentic/tests -t .`.

The 24-test suite passed before the batch, including the original false-pass
artifact, a genuinely moving-then-stopped actor with zero reported velocity,
disjoint short pauses, a frozen actor, missing tracks/map samples, lateral jitter,
wrong actor types, required checks omitted by the creator, and a failed final audit.
Existing hand-written scenes still pass the static checker. The normal scratch
smoke pair passed stuck/CCTV checks, and an extracted frame was inspected.

Generated results, actual resource usage, review frames and the final outcome are
stored with the experiment, not inferred from these code tests.
