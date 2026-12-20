# ChatScene jaywalking pilot — 2026-12-11

The released ChatScene dynamic method did not produce the requested jaywalking scene in this pilot. Direct
retrieval compiled but selected an incompatible spawn; retrieval followed by LLM snippet generation failed
compilation. This is preliminary evidence about this release, model and request, **not proof that our method is
generally better**, and not a reproduction of the paper's SafeBench evaluation. No retrieved or generated
Scenic code was repaired. The existing SENSE-VAD scene code and previous runs were left untouched.

## Method and relationship to our work

ChatScene decomposes scenario descriptions into components, retrieves Scenic snippets, assembles them and
samples simulations. Its paper uses GPT-4 to expand a manually checked snippet library, Sentence-T5 embeddings,
and separate behavior, geometry and spawn databases. Its evaluation searches for collisions against RL ego
policies: 50 simulations per scenario/route, parameter-range updates every 10, and two selected scenes.
That objective differs from delivering a visible, rule-compliant anomaly/nominal video pair.
[Paper, sections 3–4](https://arxiv.org/html/2405.14062v1).

The tested public release is commit `1f517720efcd0a4ae13d4e091891425386a02745`. It has 58 behavior,
14 geometry and 34 spawn description/snippet pairs. Its dynamic code computes embedding dot products and
retrieves the top three. Default mode uses the first snippet; `--use_llm` supplies those three examples to
an LLM for each component. Its compiler failure handler has an unimplemented LLM-repair TODO.
The shipped compiler is Scenic `2.1.0b4`.
[Retriever](https://github.com/javyduck/ChatScene/blob/1f517720efcd0a4ae13d4e091891425386a02745/retrieve/retrieve.py),
[retrieval/assembly helpers](https://github.com/javyduck/ChatScene/blob/1f517720efcd0a4ae13d4e091891425386a02745/retrieve/utils.py).

Our system also has a constrained abstraction: the model writes a `kit.Scene` subclass, rather than arbitrary
CARLA infrastructure. Therefore “we use an abstraction” is not a convincing distinction. The more defensible
hypothesis is that ground-truth checks, visual auditing, repair feedback, and explicit nominal-twin verification
improve delivered rule compliance. That hypothesis still needs a controlled experiment.

## Budget and inputs

Reference: `runs/jaywalk_0912_r9_fewshot`, with the saved spec and config. Its trace contains 7 calls,
27,024 prompt tokens and 4,828 completion tokens (31,852 total). It rendered two clips in 57.9 seconds;
total recorded run time was 208.8 seconds. This is one successful historical run, selected after development
runs r1–r8, not an unbiased success-rate estimate.

The baseline used the same configured Gemma 4 12B Q4_K_M model through the repository's existing llama.cpp
launcher, with thinking disabled. Current model snapshot and server settings are saved in `server_metadata.json`.
The historical r9 trace does not record a weights hash, so exact historical checkpoint identity is not proven.
Extraction/generation temperature was zero, following ChatScene's GPT transport. Each attempt had ceilings
of 7 calls, 27,024 input tokens and 4,828 output tokens; the adapter checks tokens before requesting generation
and records returned usage. These are **ceilings**, not forced equal spending. No additional failure-repair
calls were invented for ChatScene to consume its unused allowance.

The first two attempts received the original spec's requirements, nominal rule, camera and constraints in a
plain-text serialization. A third, exploratory prompt-format check retained those rules and explicitly added
a straight road, an ego vehicle and a right-front sidewalk start. This paraphrase was prepared and run before
the user's instruction against further fixes; it is not the primary identical-input result.

| Attempt | Calls | Input tokens | Output tokens | Compile/sample | Result |
|---|---:|---:|---:|---|---|
| Our saved r9 | 7 | 27,024 | 4,828 | Python render completed | Existing accepted anomaly/nominal pair |
| ChatScene direct retrieval, original requirements | 1 | 876 | 79 | Both pass | Wrong spawn; diagnostic render shows no crossing |
| ChatScene retrieval + LLM, original requirements | 4 | 3,673 | 698 | Compile fails | `VectorField` has no attribute `orthogonal` |
| ChatScene direct retrieval, explicit paraphrase | 1 | 851 | 69 | Both pass | Rendered on Dec 13; pedestrian starts in road and remains stationary |

All three baseline generation attempts together used 6 calls and 6,246 tokens. Including the Dec 13 follow-up,
two diagnostic simulations completed, reaching the two-render reference allowance. Setup failures produced no scene frames and are
recorded separately. We did **not** enforce or establish an equal end-to-end wall-clock/GPU-compute budget.

## What actually happened

The first extraction correctly described sidewalk departure and reaching the opposite sidewalk. Retrieval
selected the pedestrian-crossing behavior (index 9), two-way-road geometry (index 10), but spawn index 0:
directly ahead on the road, facing the opposite direction. That spawn does not put the pedestrian on a sidewalk.
The paraphrase still selected spawn 0 (score 0.8485); the appropriate right-front crossing spawn was second
(0.8356). We did not replace the top result with that candidate. It also retrieved intersection geometry for
the requested straight road. Full ranked candidates and snippets are saved.

The LLM-assisted attempt generated `roadDirection.orthogonal`; Scenic raised an `AttributeError` at line 57
before simulation. The original file and traceback remain intact. Other suspicious expressions in that file
were not repaired or counted as additional experimentally observed failures.

The direct result ran for 770 steps × 0.039 seconds = 30.03 simulated seconds. CARLA tracks show:

- Pedestrian initially inside a driving lane: **true**.
- Pedestrian time inside a driving lane: **30.03 seconds**.
- Pedestrian displacement and maximum speed: **0.0 m**, **0.0 m/s**.
- 771 recorded states; 770 video frames at 20 fps (38.5-second playback).

Frames 10, 250 and 600 were extracted with ffmpeg and inspected. They show a pedestrian standing in the road
and the approaching car stopping nearby, not a sidewalk-to-sidewalk crossing. This is a semantic failure even
though compilation and simulation completed. The observer camera has tree occlusion; its framing is an
evaluation limitation, not a claimed ChatScene camera-placement failure.

For our saved r9, rerunning existing checks gave 0/2 stuck clips and 100% CCTV field-of-view coverage over the
labeled anomaly. Its saved road checks report 7.41 seconds in the road for the anomaly and 0.0 for the nominal
twin. An anomaly crossing frame and the corresponding nominal sidewalk frame were inspected. These checks
do not independently prove every requested rule or perfect temporal-label alignment.

## Scope and execution adaptations

The original upstream top-level program was not executed end-to-end. The adapter uses its prompts, database,
retrieval equation, top-k selection and assembly procedure, replacing its GPT/Hugging Face LLM transport with
the existing local Gemma endpoint and writing artifacts to scratch paths. It uses absolute map paths and a
plain-data-only pickle loader. Sentence-T5 runs in float32 on CPU with the already installed modern
sentence-transformers stack (5.4.1), rather than upstream's pinned 2.2.1 on CUDA. This dependency/device
difference must be eliminated or equivalence-tested before publishing a strict reproduction claim.

For simulation, the diagnostic wrapper runs the unchanged Scenic file with its bundled native CARLA simulator.
It supplies daylight, a fixed observation camera, trajectory logging and CARLA Traffic Manager ego autopilot.
**It does not run SafeBench's trained RL controller, generate a nominal twin, or supply proof of native CCTV
support.** Traffic Manager behavior could affect whether the crossing trigger fires; the incorrect initial
on-road spawn is independently present in the assembled code and observed in CARLA.

The installed CARLA 0.9.12 was used to match r9's simulator family. Upstream recommends 0.9.13. ChatScene selected
Town01; r9 used Town10HD. These environment/controller/site differences preclude a fully matched end-to-end
comparison. Camera/twin requirements outside the released extraction schema must be reported as capability
coverage separately from common-task performance.

Setup record: downloaded the public repo and Sentence-T5 to `/tmp`; installed bundled Scenic, antlr runtime,
dotmap, importlib-metadata, mapbox-earcut, NumPy 1.21.6 and Shapely 1.8.5.post1 in an isolated `/tmp` venv.
Existing environments were not changed. An initial CPU half-precision embedding pass was interrupted before
any LLM call, then restarted in float32. An upstream example compiled and sampled as a compiler smoke check.
The existing CARLA server was reachable; a redundant startup failed on its occupied RPC port. Two simulation
setup attempts hit a Traffic Manager bind error because the upstream model factory ignores the TM parameter.
The wrapper then passed a free port directly to the same native simulator. Those are infrastructure failures,
not model failures or repaired scene results. No datasets or existing clips were overwritten.

## Reproduction and artifacts

Code: `agentic/baselines/chatscene.py`, `chatscene_compile.py`, `chatscene_render.py`.
Artifacts: `runs/chatscene_jaywalk_20261211/` (ignored by Git).

- `comparison.json`: combined metrics, usage and original Scenic hashes.
- `upstream_retrieve/`: frozen upstream prompts, database and retrieval source.
- `retrieval_fp32/`, `retrieval_llm/`, `paraphrase/`: exact inputs, responses, rankings, code and compiler results.
- `retrieval_render_final/observation.mp4`, `tracks.json`, `result.json`, `contact.png`, `f250.png`: completed diagnostic.
- Other setup folders/logs preserve unsuccessful infrastructure attempts.

Example commands from the repository root, using fresh output directories:

```bash
/home/carla2025/anaconda3/envs/qwen3_vl/bin/python agentic/baselines/chatscene.py \
  --upstream /tmp/chatscene-baseline-upstream --out runs/chatscene_repeat
/tmp/chatscene-runtime/bin/python agentic/baselines/chatscene_compile.py \
  runs/chatscene_repeat/scenario.scenic
/tmp/chatscene-runtime/bin/python agentic/baselines/chatscene_render.py \
  runs/chatscene_repeat/scenario.scenic --out runs/chatscene_repeat_render
```

The Gemma endpoint and CARLA server must be running for their respective stages. `--use-llm` selects the
released optional snippet-generation mode. Scene sampling is seeded, but runtime/backend differences and
Python hash ordering can still change sampled locations across processes; recorded trajectories and parameters
are the evidence for this pilot. No generated file should be hand-edited in a frozen comparison.

## What would establish an advantage

Freeze both methods and their libraries before testing, using the same unseen task descriptions and matched
model/backend, simulator, sites, ego controller, seed policy and resource ceilings. Evaluate common supported
traffic tasks first. Apply a common external camera/measurement harness to both, with no method-specific
repairs. Score compile success, simulation completion, each rule, visible event duration and cost per successful
clip; score nominal twins and labels separately as dataset capabilities.

Use repeated runs across held-out tasks/seeds, keep every failure, and use blind human review plus ground truth.
Report confidence intervals and separate dependency/setup failures from generated-code and semantic failures.
Compare both full-library and task-relevant-pattern-held-out settings: r9's `jaywalking` holdout did not remove
the closely related `cross_road` snippet. Report library construction and development effort separately from
online inference cost. The current pilot motivates that experiment; it does not replace it.

## Follow-up viewing — 2026-12-13

At the user's request, the remaining runnable paraphrase was rendered with the same diagnostic wrapper and
seed 0. No new LLM calls were made. Hash checks confirmed all three generated Scenic files remain unchanged.
The LLM-assisted case still has no video because compilation failed; it was not repaired.

The paraphrase completed 770 steps in Town05. Its pedestrian was inside a driving lane initially and throughout
30.03 simulated seconds, with **0.0 m displacement** and **0.0 m/s maximum speed**. Six extracted frames
(indices 10, 150, 300, 450, 600, 760) were inspected: the pedestrian remains in the road while the car approaches
and stops nearby. This case also fails sidewalk departure and crossing completion. Neither of the two
diagnostic videos is acceptable for the requested jaywalking event. The external autopilot caveat still applies;
this is not a finding about the published SafeBench controller.

Video: `runs/chatscene_jaywalk_20261211/paraphrase_render_20261213/observation.mp4`
(1280×720, 20 fps, 770 frames, 38.5-second playback). The same directory contains `result.json`, `tracks.json`,
`review.json` and the inspected `contact.png`. Combined results are updated in `comparison.json`.
