# Held-out evaluation: our pipeline vs ChatScene on new anomaly types

Status 2026-12-21: done. Set B (held-out, both methods, frozen v8): **0/10 for both methods** (`runs/heldoutB_v8_20261221`).

## Protocol

- **Set A** (`agentic/heldout/specs.py`, 15 types from UCF-Crime, XD-Violence and ShanghaiTech) was written before any
  run. Neither method had been tuned on these types. Run root: `runs/heldout_20261221`, driver
  `agentic/baselines/heldout_batch.py`, scoring `agentic/baselines/heldout_eval.py`.
- Both methods get the same spec text and the same limits per case: 12 LLM calls, 12,000 output tokens, 4 renders.
  ChatScene's direct and LLM-assisted modes share their allowance.
- Ours runs the iteration-5g configuration **without** the two hand-written, per-case inputs of the pilot: the
  contract checks and the rule-to-check map.
- **Scoring:** hidden contracts that neither method sees, checked the same way on our clips and on ChatScene's tracks
  (`agentic/heldout/evaluate.py`). The clip passes when **some** assignment of distinct actors of the right kinds
  satisfies every check, so role names do not matter. Ours counts as a success only if the clip was accepted **and**
  it passes the contract. ChatScene counts as a success if either mode's render passes.
- Excluded classes, which CARLA 0.9.12 cannot show: arson, explosion (fire), shooting, indoor shoplifting and
  burglary, skateboarding and jumping.
- **Set A becomes development data** once fixes are drawn from it. **Set B** (`agentic/heldout/specs_b.py`, 10 new
  types, none with a library analog) was written and frozen **before** any fix:
  `runs/heldout_setB_freeze.json` (sha256 `3aa5b6d2...`, 2026-12-21 11:54). Set B is the final held-out test.
  No pipeline change may follow from set-B results.

## Set A result (v5g, frozen code, both methods)

`runs/heldout_20261221/heldout_scores.md`. **Neither method succeeded on any of the 15 cases.**
- ChatScene: direct mode rendered 10/15 scenarios, none meets its contract (best 2/3 checks, car_on_sidewalk);
  LLM-assisted mode compiled 0/15.
- Ours: accepted 0/15, but in 9/15 cases at least one attempt meets the hidden contract (5/15 with no teleport jumps:
  sidewalk_cyclist, chasing, assault, vandalism, crowd_panic). The pipeline usually builds a correct clip and then
  rejects it, or runs out of budget just before acceptance.
- Infrastructure: CARLA crashed twice (data-disk corruption, then a runtime segfault). Interrupted cases were rerun
  from scratch; see `runs/heldout_20261221/RESUME_NOTE.md`.

Failure causes of ours, all 15 cases (each fixed by a v6 flag, unless noted):

| Cause | Cases | v6 fix |
|---|---|---|
| Creator check contradicts the request / does not fit the behaviour | sidewalk_cyclist, assault, car_break_in, fighting | `feedback_can_drop_checks`, `check_history`, calibration notes (generation revision 6) |
| `max_speed` reads 0 for kinematic actors | throwing_object, vandalism, rear_end_collision | `speed_from_positions`, calibration note |
| Feedback cannot see why an actor left the surface | sidewalk_runner, riot_crowd | `lane_timeline` |
| Code revision loops to the token limit | car_on_sidewalk | `loop_guard`, `revise_token_cap` |
| Budget runs out at the very last step | chasing (calls), crowd_panic (renders) | `twin_only_final` (calls); renders: not fixed |
| carla type errors crash renders | fighting, robbery_snatch | `codecheck_types` |
| Only 1 of 4 crowd actors tracked; walk() given a location | riot_crowd | `track_all_actors`, `codecheck_types` |
| Same numbers in every round (revision did not touch the cause) | assault, car_break_in, hit_and_run | `check_history` |
| Real teleports in the choreography | fighting, robbery_snatch, rear_end_collision, hit_and_run, throwing_object | jump gate (already on); more specific message |
| Scene logic never reaches the anomaly | arrest, car_break_in | not fixed directly |

## Set B result (held-out; frozen v8 vs ChatScene)

`runs/heldoutB_v8_20261221/heldout_scores.md`, run from `/home/carla2025/frozen_setB_v8_20261221` (source snapshot
sha256 `abb8c7c7...`); set-B specs byte-identical to the freeze (`3aa5b6d2...`). No pipeline change was made after
looking at any set-B result.

**Success (accepted + hidden contract met + no teleports): ChatScene 0/10, ours 0/10.**

Exploratory graded numbers (defined after the run, so not a pre-registered metric):

| | ChatScene | Ours (all attempts) | Ours (attempts without teleports) |
|---|---|---|---|
| A runnable/rendered result | compiled 8/20 mode-runs; full render in 6/10 cases | a rendered clip in 9/10 cases | |
| Mean best share of contract checks met | 0.19 | 0.47 | 0.22 |
| Cases with a contract-meeting attempt | 0 | 2 (pickpocket_following, sideswipe_and_flee) | 1 (pickpocket_following) |

Without teleporting clips, ours (0.22) and ChatScene (0.19) are about even on set B. On set A (v5g, before any fix) the
same numbers were ChatScene 0.08, ours 0.72 / 0.42.

Why ours failed set B (analysis only):
- **Props** (grab, carry, drop): teleporting held objects or objects left behind: littering_dumping, grab_and_run.
- **carla API errors** still burn renders: abandoned_car_in_lane (Rotation passed as yaw through a variable; the
  rule only matches a literal carla.Rotation), road_rage, bicycle_theft.
- **Budget at the last step**: pickpocket_following produced two correct anomaly clips (5.0 audit, contract 4/4, no
  jumps); the first twin was rejected by a fair nominal check (3.3 m vs >= 5 m "far behind"), the second could not
  render (4 renders used).
- **Wrong timing / movement**: loitering (stands 6-7 s of 12), person_lying_in_road (falls before reaching the road),
  motorbike_on_sidewalk (motorbike never moves; ChatScene came closer here).
- **Teleporting vehicles**: sideswipe_and_flee (all 3 attempts meet the contract but teleport), road_rage.

## Development on set A after v5g (ours only; ChatScene is unchanged)

| Version | Run | Success | Notes |
|---|---|---|---|
| v5g | `runs/heldout_20261221` | 0/15 | 9/15 cases had a contract-meeting attempt that was rejected |
| v6 | `runs/heldoutA_v6_20261221` | 1/15 (chasing) | riot_crowd lost to a false alarm of the new tracking rule; hit_and_run accepted but fails the contract (car stops 3 s) |
| v7 | `runs/heldoutA_v7_20261221` | 2/15 (sidewalk_runner, chasing) | the first v7 attempt broke at the creator (bracket mismatch, labelled quotes): kept as `.aborted_creator_json`; crowd_panic lost to a second tracking-rule false alarm |
| v8 smoke | `runs/heldoutA_v8smoke_20261221` | 3/3 (vandalism, assault, robbery_snatch) | only the three cases the v8 fixes target; all three failed in every earlier version |

v7 flags (on top of v6): `keep_valid_ideas`, `feedback_travel`, `relax_invented_thresholds`, `revise_from_best`,
`grounded_checks`, generation revision 7 (walker keeps its last command; lenient thresholds when the request has none;
`down_s` metric). v8 = v7 + `contact_frame` (judge also sees the in-view closest approach of the main actor to another
person) + `visibility_short_events` (an event shorter than 3 s passes when >= 90% of it is in view). Code fixes made
during the v7 run (apply to v7 and v8 configs alike): tolerant quote matching, salvage of creator answers with broken
outer JSON, drop-check fall-through and label stripping, codecheck rules for site-number indexing, walker helpers on
vehicles, yaw/Rotation, Transform(location, vector), unit2d(numbers), find()[i], and the tracking rule's two false
alarms (comprehension, explicit indices).

Scoring changes, made before set B ran and applied to every set-A run as well: `xy_max_speed` is scored as the fastest
0.5 s average (single-frame speeds read a 1.25 m/s walker as 3.4 m/s), and teleport jumps are counted for both methods
("success with no teleport jumps").

Known scoring limitations: the hidden contracts do not check camera visibility (ChatScene's camera differs); "stopped"
is a poor proxy for "scuffling in place" (fighting).

## Set A, first 4 cases (before the crash)

| Case | Ours | Why ours failed | ChatScene |
|---|---|---|---|
| sidewalk_runner | fail (3 rounds) | The runner left the sidewalk after ~14 m and drifted into the lane on the bending road; feedback only moved the kerb offset | direct mode rendered, but its pedestrian never moved; LLM mode did not compile |
| sidewalk_cyclist | fail; **round 0 passes the hidden contract** | The creator's own check `starts_on_sidewalk == 0` contradicts the request; feedback then moved the bike off the sidewalk | direct mode rendered, but its cyclist never moved; LLM mode did not compile |
| car_on_sidewalk | fail | A code revision looped (`# We'll use a small step.`) to the 6,144-token cap, which exhausted the case's output budget | direct mode rendered, car drove 87 m (sidewalk share still needs the map probe); LLM mode did not compile |
| chasing | fail; **all 3 attempts pass the hidden contract** | Round 2 passed and its twin rendered, but the final re-audit needed a 13th LLM call | not scored yet |

`throwing_object` was interrupted by the CARLA crash; it will be rerun from scratch, and the interrupted attempt is kept
as `throwing_object.partial_0`. `assault` was stopped during ChatScene's render.

## Fixes (all behind config flags, off by default; tests in `agentic/tests/test_setA_fixes.py`)

| Flag | Fix | Set-A evidence |
|---|---|---|
| `loop_guard` | Stream the answer and stop it when the same 1-4 lines repeat 8 times; exact token counts via the server's tokenizer; retry with a note | Replaying the car_on_sidewalk revision: it loops about 1 time in 2; the guard stopped it at 2,559 tokens, and the retries finished normally. DRY sampling was tested and rejected: it produced code with syntax errors. |
| `revise_token_cap` | A revision or repair may use at most about 1.6x the current code's tokens + 800 | car_on_sidewalk |
| `lane_timeline` | Feedback sees each actor's measured surface segments (Sidewalk / Shoulder / Driving) with times and distance travelled | sidewalk_runner: "Sidewalk 0-8.2 s (0-14 m); Shoulder 8.4-11.9 s; Driving 12.3-15.8 s" |
| `feedback_can_drop_checks` | Feedback may name one **failing** creator check that contradicts an exact quote from the request. It is dropped (at least one anomaly check must remain) and the same clip is judged again; the VLM audit must still pass | sidewalk_cyclist |
| `twin_only_final` | After the anomaly passes, describe only the nominal frames and ask the twin question (2 calls instead of 3) | chasing |

The gate message for position jumps no longer says "small step", which probably seeded the loop. Not fixed: in chasing
round 0, the judge said the actors were "not visible" although the measured visibility gate passed.

## Disk problem (blocks every render)

- CARLA crashes at startup:
  `SkeletalMesh .../Mini2021/SK_Mini2021: Serial size mismatch: Got 8526526, Expected 11484996`. The file has its
  correct size but contains 498 zeroed 4 KB blocks.
- The kernel reports `EXT4-fs error` on `/dev/nvme0n1p1` (`/mnt/newdisk_lokman`): "error count since last fsck:
  18097", first error about 8 months ago, new errors 2026-12-20 and 2026-12-21.
- `git fsck` of the repo is clean, and no source file contains zeroed blocks.
- Full copy of the project (including runs) at `/home/carla2025/backup_sense_vad_20261221/`.
- Needs sudo:
  - `sudo nvme smart-log /dev/nvme0n1`
  - unmount, then `sudo e2fsck -f /dev/nvme0n1p1`
  - reinstall CARLA 0.9.12 from its archive (on another disk if the drive reports media errors)

## Next

1. After the disk repair, finish set A (resume skips finished cases and reruns interrupted ones), then score it:
   `python3 -m agentic.baselines.heldout_eval runs/heldout_20261221`.
2. Rerun set A with the fixes on (development, ours only) to measure the improvement.
3. Run set B with both methods: the held-out result.
