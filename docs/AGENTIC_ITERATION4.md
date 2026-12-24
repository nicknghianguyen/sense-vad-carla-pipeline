# Agentic pipeline: iterations 4–5c (2026-12-20)

Same three frozen pilot specs, seed, model (Gemma-4-12B Q4), contracts and per-case limits as iteration 3
(12 LLM calls, 12,000 output tokens, 4 renders). This is **development evidence on known failures, not held-out
evaluation**: several fixes below were written from failures on these same prompts.

## Decision taken

The user chose to give the VLM auditor the mechanical (trajectory) checks to support its decision
(`cfg.judge_uses_checks`, default off; iteration 3 is unchanged with it off). The judge is told that:
- the measured checks are the evidence for motion, speed, braking, stops, weaving, durations and lane position;
- the still-image observer is the evidence for actor type, position, visibility and realism;
- a failing check still forces a fail.

In iteration 5b the nominal-twin call got the same rule.

**Auditor-only replay** (no rendering) on 6 saved clips with known behaviour:
- 5 clips verified as correct flipped from fail to pass.
- The broken 0.53 m weave still failed.
- On the iteration-2 pedestrian, the judge scored visibility 5/5 even though the observer said "not visible" in
  7 of 14 frames. The separate measured visibility gate (≥ 3 s in view) still applies.

## Results

| Run | Change added | Braking | Cyclist | Pedestrian |
|---|---|---|---|---|
| 4 | judge uses checks | fail: creator copied an example check | fail: twin drift 0.719 > 0.70; then out of budget with a passing pair | fail: never in lane |
| 4b | placeholder check schema (rev 4) | **accepted** r0 | **accepted** r0 | fail: never in lane |
| 5 | static checks: NameError, ctx alias, ALLOW_STREET | **accepted** r0 | abort: observer JSON malformed 3x | fail: correct pair r1 rejected by twin judge |
| 5b | JSON salvage; twin judge trusts passing checks | – | fail: twin drift 0.728 > 0.70 (r0, r1) | fail: never in lane |
| 5c | site-helper arity check; pedestrian recipe (rev 5) | – | – | **accepted** r0 |

Usage of the accepted runs:

| Run | Case | LLM calls | Output tokens | Renders |
|---|---|---|---|---|
| 4b | braking | 7 | 4,726 | 2 |
| 4b | cyclist | 7 | 4,375 | 2 |
| 5 | braking | 7 | 4,396 | 2 |
| 5c | pedestrian | 8 | 4,999 | 2 |

Checked by hand (trajectories and extracted frames):

- **Braking (4b):**
  - Measurements: 4.7 m/s, brakes in 0.86 s, stopped 7.7 s, in the ego lane at onset.
  - Nominal twin: never stops.
  - In frame: a small white car 25–34 m from the pole camera, in busy traffic.
- **Cyclist (4b):**
  - Measurements: weave 1.16 m peak-to-peak, 6 reversals, riding away from the camera from 20 m out to 38 m.
  - Nominal twin: within 0.17 m.
  - The weave is hard to see in stills.
- **Pedestrian (5c):**
  - Measurements: stands in the Driving lane for 16.4 s.
  - A car stops behind them.
  - Nominal twin: 100% on the sidewalk.
  - Clearly visible.

## Failures found and fixed

1. **Creator copied the schema's example check.**
   - What happened: the creator copied `max_across_m >= 6 / <= 1.5` verbatim onto a braking car, which can never
     pass it.
   - Fix: revision 4 shows placeholders instead of a copyable example.
2. **Pedestrian never reached the lane (iterations 4 and 4b).**
   - What happened: no generated scene set `ALLOW_STREET = True`, so kit's sidewalk guard stopped the walker at
     the road edge. One scene instead passed it as a `kit.walk(...)` argument, which raises a TypeError.
   - Fix: a static error is raised when an anomaly check needs a person in the road (`needs_street`) and the
     class does not set it, or when it is passed as an argument.
3. **Render crashes the static check missed.**
   - Crashes: `NameError` (`r` used in `setup()`), `ctx.sim_dt` read through a `ctx = self.ctx` alias, and
     `s.along(a, d)`.
   - Fix: three new static rules. All iteration-4/5 crash files are caught, and nothing in `scenes/` is flagged.
4. **Observer returned malformed JSON.**
   - What happened: 20 valid entries, but `]}` closed the array after each line. At temperature 0 the same answer
     came back three times, and the case was aborted.
   - Fix: `ask_json(..., salvage=)` with `salvage_images`.
5. **Twin judge believed the observer over the checks.**
   - What happened: the observer said "crossing the road" for a twin measured 100% on the sidewalk (frames
     confirm it).
   - Fix: `TWIN_CHECKS_GUIDE`.
6. **Pedestrian crossed too late and too slowly.**
   - What happened: it never reached `target_d` before the clip ended.
   - Fix: revision 5 adds `PED_NOTES_V5`, a recipe taken from the one generated scene that passed (iteration 5,
     round 1). This is task-shaped leakage and must be disclosed.
7. **`math.hypot` with three arguments** in `evidence.visible`. It breaks under Python 3.7 and was replaced with
   an equivalent formula.

## Open item for the user (resolved 2026-12-20)

The cyclist nominal limit `lateral_span_m <= 0.7` rejected twins at 0.72-0.73 m. The user approved relaxing it to
<= 0.8 (iteration 5d on). The real cause was the metric, not the `kit.Rider` controller: the road bends, and the path
was compared with a straight line. Fixed in 5e (see "Iterations 5d-5g"); every nominal ride now measures 0.10-0.35 m.

## Infrastructure

- The conda env `sensevad_912` had been deleted (around 2026-12-17). It was recreated with the original recipe:
  clone `carla_912`, then install `opencv-python<4.9`, `shapely<2.1` and `networkx<3`. Versions are identical.
- Batches and replays run with base `python3`. The 3.7 env is only the render subprocess.

## Where things are

- Runs:
  - runs/comparison_3cases_iteration4_20261220
  - runs/comparison_3cases_iteration4b_20261220
  - runs/comparison_3cases_iteration5_20261220
  - runs/comparison_3cases_iteration5b_20261220
  - runs/comparison_3cases_iteration5c_20261220
- Auditor replay: runs/comparison_3cases_iteration3_20261215/audit_replay_judge_uses_checks
- Videos: runs/iteration3_videos.zip, runs/iteration4_4b_videos.zip and runs/iteration5_videos.zip, each with a
  README.
- Driver: `agentic/baselines/iteration4.py`, with the options `--generation-revision` and `--iteration 5|5b|5c`.

## Iterations 5d-5g (2026-12-20)

| Run | Change | Braking | Cyclist | Pedestrian |
|---|---|---|---|---|
| 5d | cyclist nominal `lateral_span_m <= 0.8` (user decision; was 0.7) | - | fail | - |
| 5e | lateral metrics about a quadratic fit (road bend) | - | fail | - |
| 5f | rules fully measured by contract checks decided by them; `find()` blueprint names checked | **accepted** (0.78 m jump) | **accepted** | **accepted** |
| 5g | one-frame position jump gate (`jump_ratio = 3`) | **accepted** | **accepted** | **accepted** |

- **5d:** the nominal twin read 0.93 m against a straight line. In CARLA the rider stayed within 0.09 m of the lane
  centre; Town10HD road 5 bends ~12 deg over the ride. The 5b failures (0.72-0.73 m) were the same bend, not bike
  steering drift. `motion_checks.detrend_bend` now removes a least-squares quadratic before `lateral_span_m` and
  `lateral_reversals`. Re-measured: every nominal 0.10-0.35 m; every accepted anomaly still >= 1.06 m; one
  never-accepted iteration-4 anomaly falls from 1.13 to 0.94 m. The 0.8 m limit is kept; 0.7 would now also pass.
- **5e:** every cyclist check passed, but the judge failed the weaving rule because the observer read a small rider in
  a palm-tree shadow as "falling off a motorcycle" (frames: upright rider). `cfg.rule_checks` (hand-authored in
  `baselines/iteration4.RULE_CHECKS`) now decides braking A1-A2, cyclist A1-A2 and pedestrian A2 from the contract
  checks; visibility, realism, actor type and nominal rules stay with the judge. Round 1 crashed twice on an invented
  blueprint name (`'bike_bicycle_01'` passed to `find()` through an attribute); codecheck now catches that.
- **5f:** all three accepted in round 0, with no rule overrides needed. Cyclist: 1.23 m weave, 4 reversals, twin
  0.22 m. Pedestrian: 13.7 s stopped in the lane, twin 100% on the sidewalk. Braking: correct stop, but the car jumps
  0.78 m in one frame at the brake onset (the generated scene clamps its start position, then brakes from a separately
  computed point). Nothing measured caught it.
- **5g:** `evidence.track_jumps` fails a clip (anomaly) or twin (nominal) where a non-ego actor moves faster than
  max(8 m/s, 3 x its 95th-percentile speed) in one frame after the trigger. On iterations 4-5f it flags 6 of 43 clips:
  the 5f braking clip and 5 failed rounds (150-318 m/s); no other accepted clip.
- **5g result:** all three accepted in round 0, no jumps in any of the six clips, no rule overrides needed (the
  judge agreed with the checks). Cyclist 1.33 m weave / 7 reversals, twin 0.20 m; braking 5.1 m/s -> stop in 0.86 s,
  stopped 7.4 s (small, ~33 m, partly behind a nearer car); pedestrian 16.0 s stopped in the lane, twin 100% on the
  sidewalk. Frames checked. Still development evidence: the rules, gates and recipes were written from failures on
  these same three prompts.
- Videos: `runs/iteration5d_5e_5f_videos.zip`, `runs/iteration5g_videos.zip` (README inside each).
