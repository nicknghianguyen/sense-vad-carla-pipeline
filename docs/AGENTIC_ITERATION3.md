# Agentic pipeline: iteration 3

Development iteration on the iteration-2 failures (`runs/comparison_3cases_iteration2_20261215`, kept unchanged).
New run: `runs/comparison_3cases_iteration3_20261215`, driver `agentic/baselines/iteration3.py`. Same three specs
(byte-identical to iteration 1), seed 0, Gemma 4 12B Q4 checkpoint, CARLA 0.9.12 environment and ceilings
(12 LLM requests, 12,000 output tokens, 4 render attempts per prompt). ChatScene results are reused unchanged.

## What the iteration-2 artifacts show

| Case | Recorded evidence | Cause | Kind |
|---|---|---|---|
| Braking, all 3 rounds | Lead car moves from frame 0 and stops by frame ~150; the ego reaches the site road around frame 450-500. At the trigger the car is on another road; post-trigger speed 0; CCTV 0 s. | Generated `update()` ran its own timer and ignored `t=None` before the trigger; 8-12 m/s drove the car to `a=72-98`, past the ~60 m site road. The prompt never stated the trigger contract, the site's along-range or the ego's 3.3-4.4 m/s. | generation |
| Cyclist, round 0 | Raw x stays within -104.4..-103.0 (~1.2-1.4 m weave) but `lateral_span_m` = 14.1 m. VLM: "crossing the road". | `route_frame` projects points past the end of the ego path onto its last (turned) segment, so along-road travel reads as lateral. Weave happened ~40 m from the pole camera, at a zebra crossing. | **evaluator bug** + framing |
| Cyclist, round 1 | Feedback: "lateral movement too extreme (-10.4 m)" and cut the amplitude to 0.5 m; the real weave fell to 0.53 m with 0 reversals. | The broken metric misled the repair loop. | evaluator bug (propagated) |
| Pedestrian, rounds 0-1 | Walks from Sidewalk into Driving lane 5/-2 and stands 7.6 s (iteration 1: 0.156 s). No anomaly labels. | `mark_start` sat behind `kerb_dist >= target-0.1`, unreachable once the code switched to the stop branch at `<= 0.2`. The "in view 0 s" gate was only a side effect. | generation |
| Pedestrian, round 2 | All programmatic gates pass (7.57 s stop in the Driving lane, 13.1 s in CCTV view). VLM fail, mean 2.5: "walking across the road in all frames". | Stills cannot show standing still; the person was ~36 m from the camera. | auditor evidence |
| Reporting | Every failed check listed twice; every gate tagged `visibility`. | Creator copies required checks into its own list; hard-coded category. | bookkeeping |

The cyclist's interrupted request was charged its full 6,144-token allowance by the recovery, which ended that run
after two renders. That accounting rule is unchanged.

Re-scoring the saved iteration-2 renders with the iteration-3 evaluator (`python3 -m agentic.baselines.rescore
runs/comparison_3cases_iteration2_20261215`) gives: braking still fails all rounds; cyclist round 0 passes every
contract check (span 1.17 m, 6 reversals, 7.7 s within 40 m); cyclist round 1 fails (0.53 m, 0 reversals);
pedestrian rounds 0-1 fail only on labelling; round 2 passes every gate.

## Changes

Evaluator (measurement fixes; they apply equally to any method's clips):
- `lateral_span_m`, `lateral_reversals` and `forward_progress_m` are measured about a straight line fitted to the
  actor's own post-trigger path, oriented by the ego's heading (`motion_checks.line_frame`). This assumes a
  straight road over the window, which all three requests specify.
- The motion summary given to the feedback agent uses the same frame for actors moving along the road (axis within
  35 deg of the ego heading, at least 5 m of travel). Crossing actors keep the ego-route frame.
- New `ahead_same_lane_at_onset` replaces `ahead_same_lane_at_trigger` in the braking and cyclist contracts. The kit
  keeps the ego about `VIEW_GAP + key_s * speed` back at the trigger, often still on the approach road, so a
  correctly timed scene could not pass the trigger-time test. It accepts the same road/lane id, or a position within
  1.75 m of the ego's line, because road ids change at segment seams. **This is a contract change between
  iterations.**
- CCTV visibility counts only within 40 m (`cctv_max_dist_m`; the default stays 60). Stricter than iteration 2.
- Duplicate checks are reported once. Gates get a category (labels, visibility, timing, placement, actor_type,
  behavior). Without a labelled window, only the labelling gate is reported.

Auditor evidence:
- `zoom_strip_s=0.5`: each zoom image is a strip of one fixed crop at t, t+0.5 s and t+1 s, with the red box kept
  where the actor was in the first panel. A standing pedestrian stays in the box; a walker leaves it. This was
  checked on the iteration-2 pedestrian clip (frames 453 and 588). Strip images are wider, so each panel gets fewer
  vision tokens.

Generation (`generation_revision=3`; revision-2 text is byte-identical, which a test checks):
- Trigger contract: hold every actor until `t` is not None, the meaning of `key()`, the site along-range from
  `s.road_len`/`s.s_mid`, the ego's speed past the site, the distance budget, `cctv_focus` over the whole path, and
  `mark_start` on the transition tick.
- **Task-shaped notes:** car-braking kinematics as a function of elapsed time, and the bike controller's amplitude
  attenuation. They come from analysing failures on these same prompts. That is development leakage, so iteration 3
  is not evidence of generalisation.

## Validation

`python3 -m unittest discover -s agentic/tests -t .`: 36 tests pass. These are the 24 from iteration 2 plus 12 in
`test_iteration3.py`: the turning-ego/straight-bike regression, a straight rider, the summary frame, a crossing
pedestrian, onset-lane cases, gate categories, the no-window gate, the CCTV distance limit and revision isolation.

## Results

Batch: `runs/comparison_3cases_iteration3_20261215` (`results.json`, `batch.log`). No clip was accepted.

| Case | Round 0 | Round 1 | Round 2 | Usage (calls / out tok / renders) |
|---|---|---|---|---|
| Braking | all gates pass (4.8 m/s, 0.94 s brake, 5.3 s stop, ahead in lane at onset, CCTV 6.3 s); VLM fail 3.0 | all gates pass (6.3 s stop, CCTV 7.3 s); VLM fail 2.0 | braking 1.56 s > 1.5; CCTV 0 s | 10 / 6,778 / 3 |
| Cyclist | all gates pass (span 1.63 m, 8 reversals, CCTV 8.0 s); VLM fail 1.0 | all gates pass (2.22 m, 11 reversals, CCTV 4.8 s); VLM fail 1.25 | not in the ego lane at onset (span 3.7 m) | 10 / 7,549 / 3 |
| Pedestrian | 3 render crashes: `kit.walk(ped, 'left', 1.0)`, then `su.unit2d(dx, dy)` twice; idea abandoned | - | - | 4 / 5,405 / 3 |

Compared with iteration 2, the generator now produces braking and weaving clips that pass every hand-authored
trajectory contract (iteration 2: none for braking; cyclist only under the buggy metric). The binding constraint is
now the VLM auditor. It rejected all four gate-passing clips. The blind observer described the stopped car as
"driving" and the riding cyclist as "standing" in all 14 images. The motion strips were present (the stop is
visible in the frame-496 strip). Its false rejections then drove the feedback loop to "fix" correct clips, and
both cases regressed in round 2.

### Auditor-only replay (diagnostic, outside the inference budgets)

`agentic/baselines/audit_replay.py` re-ran only the auditor, with `observer_motion=true`, on six saved clips whose
behaviour was verified from trajectories and inspected frames. Output: `audit_replay_observer_motion/`.

| Clip | Behaviour (verified) | Old | New | Observer on the strips |
|---|---|---|---|---|
| iter-3 braking r0 | stops 5.3 s | fail 3.0 | fail 3.0 | "moving forward" x7 (wrong on stopped panels) |
| iter-3 braking r1 | stops 6.3 s | fail 2.0 | fail 3.0 | "moving forward" x7 (wrong) |
| iter-3 cyclist r0 | weaves 1.6 m | fail 1.0 | pass 4.25 | "riding towards the right" x7 (weave not described) |
| iter-3 cyclist r1 | weaves 2.2 m | fail 1.25 | fail 3.0 | "moving straight" x7 (wrong) |
| iter-2 pedestrian r2 | stands 7.6 s in lane | fail 2.5 | pass 5.0 | "crossing the road" on standing panels (wrong) |
| iter-2 cyclist r1 | no weave (0.53 m) | fail | fail 3.0 | track checks fail |

The observer gives nearly one answer per clip and does not read motion from the strips. The two new passes come
from the judge weighting the measurements, not from correct visual evidence. `observer_motion` therefore stays off
(default) and is not part of the iteration-3 protocol.

### Also fixed after the batch (not used by it)

`codecheck` now rejects, before rendering, `su.unit2d` called with scalar arguments and `walk(...)` called with a
literal direction. That covers all three pedestrian crashes. No hand-written scene in `scenes/` is flagged. Tests: 40
pass.

## Open decision

The Gemma-12B auditor cannot judge temporal behaviour (stop, braking, weaving) from frames, even with motion strips.
Options:
1. Let the trajectory contracts decide temporal and kinematic rules, and restrict the VLM to what stills can show:
   the actor is present, recognisable as the right type and visible to the camera, plus realism and nominal-twin
   cleanliness. This makes acceptance depend on hand-authored contracts, which the paper must state.
2. Use a stronger or video-capable auditor through `auditor_url` (a cross-model audit), keeping the VLM veto.
3. Keep the current veto and report the false-rejection rate as a limitation.
