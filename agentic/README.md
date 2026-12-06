# Agentic scene generation (user rules -> audited CARLA clips)

A closed loop that turns a user's anomaly rules into a rendered, labelled anomaly clip + its nominal twin, with a
vision-language model auditing the rendered frames and the system revising the scene until the audit passes.
One local model (Gemma 4 12B, Q4_K_M, with its vision projector, served by llama.cpp) plays every role.

```
 user spec (rules, camera)
        |
   [1] Scene Creator ---------------- ideas: stories for both variants, actors, place, key moment, label span
        |                                          ^
   [2] Scene Synthesizer -- code --> static check -+--(errors)--> repair          (no render cost)
        |                                          |
   CARLA render (anomaly) --(crash traceback)------+--> repair
        |
   evidence: main actor's per-frame visibility in the requested camera (tracks + camera matrices),
             frames sampled where it is on screen, numeric gates
        |
   [3] Auditor (VLM) -- verdict, 0-5 scores, issues
        |  fail                                  pass
   [4] Feedback -- route --+-- code: revision instructions -> [2]     -> render nominal twin (same seed)
                           +-- concept: back to [1] with the why      -> final audit (twin must stay normal)
                                                                       -> accepted/
```

## Files
| File | Role |
|---|---|
| `spec.py` | the user request: `anomaly_rules`, `nominal_rules`, `camera` (ego / cctv / both), `constraints` |
| `agents.py` | the four agents (prompts + output schemas) |
| `knowledge.py` | toolkit reference given to the agents, read live from `docs/HOW_TO_CREATE_SCENES.md` and `scenes/` |
| `codecheck.py` | static checks: allowed imports, no invented `kit.` / `su.` / `site.` / `ctx.` names, all randomness in `randomize()`, twin rules, entry point |
| `render.py` | runs a scene in CARLA, trims the spawn frames, tells code crashes from server failures |
| `evidence.py` | visibility metrics and frame sampling from `labels.json` + ffmpeg |
| `orchestrator.py` | the loop, budgets, acceptance gates, run folder |
| `llm.py` | OpenAI-compatible client (stdlib only), JSON / code extraction, trace logging, scripted LLM for tests |
| `serve_gemma.sh` | starts llama-server with Gemma 4 12B + mmproj |
| `specs/` | example user specs |
| `tests/test_offline.py` | offline tests: checker vs every real scene, parsing, the whole loop with a fake renderer |

## Run
```bash
./agentic/serve_gemma.sh &                                  # Gemma on :8093 (NGL=0 for CPU-only testing)
cd $CARLA_ROOT && ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000 &
export SENSEVAD_PY=<python with carla>  CARLA_ROOT=<carla folder>
python3 -m agentic ping                                     # both servers reachable?
python3 -m agentic ideas agentic/specs/loitering_car.json   # creator only
python3 -m agentic synth agentic/specs/loitering_car.json --out /tmp/try   # + synthesizer + static check
python3 -m agentic run   agentic/specs/loitering_car.json   # full loop -> runs/<stamp>_<title>/
python3 -m unittest discover -s agentic/tests -t .          # offline tests
```
The orchestrator only needs Python >= 3.8 and ffmpeg; the scenes run in `SENSEVAD_PY` (the CARLA environment).

## Design choices
- **The synthesizer writes a `kit.Scene` subclass, not raw CARLA code.** The kit owns the sync loop, sites, ego
  car, cameras, labels and the walker workarounds (no ragdoll, static bones, kerbs, stuck walkers). A 12B model
  writing ~100 lines of choreography against a documented toolkit succeeds far more often than one writing a
  1000-line raw-API script, and the anomaly/nominal twin structure comes for free.
- **Cheap failures first.** Static checks and crash tracebacks are repaired before any audit; a VLM call is skipped
  when the numbers already show the actor never entered the camera (`audit_when_gates_fail`).
- **Grounded audit.** Frames are sampled where the simulator says the main actor is in view, captioned with time
  and distance, and paired with the nominal twin at the same instants.
- **Infrastructure errors are not the agent's fault.** Server time-outs are retried, not "repaired".
- **Everything is logged** (`llm_trace.jsonl`, `events.jsonl`, every round's code / audit / feedback) for analysis.

## Experiments this enables
Each switch in `config.py` turns one component off; `summary.json` has per-run statistics (rounds, repairs, renders,
LLM calls, wall time, acceptance).
| Ablation | Switch |
|---|---|
| no static checker | `use_static_check: false` |
| no VLM auditor (numeric gates only) | `use_auditor: false` |
| no feedback agent (raw audit issues to the synthesizer) | `use_feedback_agent: false` |
| one-shot (no loop) | `max_iterations: 1, max_repairs: 0` |
| other auditor model | `auditor_url` |
Suggested measures: acceptance rate and rounds-to-accept per spec; auditor-human agreement on a labelled subset
of clips; rule compliance by human raters; and downstream use (training a VAD model on generated clips and testing
on real anomaly videos).

## Known limits
- Renders are sequential (one CARLA server = one render). Gemma (~8 GB) and CARLA (~6-7 GB) share the GPU.
- The repo targets CARLA 0.9.16. On another version, kit helpers and blueprints may behave differently.
- Generated scenes get the same safeguards as hand-written ones only if they use the kit helpers; the static
  checker enforces the API surface, not the choreography's quality (that is the auditor's job).
