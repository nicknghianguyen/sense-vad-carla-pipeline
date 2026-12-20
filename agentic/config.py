"""Run configuration: where the LLM server and the CARLA environment are, and the loop budgets.

Defaults can be overridden by a JSON file (--config) and then by environment variables:
  SENSEVAD_LLM_URL      OpenAI-compatible chat endpoint (llama-server: http://127.0.0.1:8093/v1/chat/completions)
  SENSEVAD_LLM_MODEL    model name sent in the request (llama-server ignores it)
  SENSEVAD_PY           Python interpreter that has the `carla` module (the scenes run in it)
  CARLA_ROOT            CARLA install (the scenes import its navigation agents)
"""
import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCENES = REPO / 'scenes'


@dataclass
class AgentCfg:
    temperature: float
    max_tokens: int
    thinking: bool = False           # Gemma 4 reasoning mode (slower; reasoning is kept in the trace)


@dataclass
class Config:
    # LLM endpoint (one model plays every role; roles can be pointed elsewhere with the *_url fields)
    llm_url: str = 'http://127.0.0.1:8093/v1/chat/completions'
    llm_model: str = 'gemma-4-12b-it-Q4_K_M'
    llm_timeout_s: float = 900.0
    auditor_url: str = ''            # empty = llm_url (lets a different VLM audit, e.g. for a cross-model ablation)
    creator: AgentCfg = field(default_factory=lambda: AgentCfg(0.8, 4096))
    synthesizer: AgentCfg = field(default_factory=lambda: AgentCfg(0.2, 6144))
    auditor: AgentCfg = field(default_factory=lambda: AgentCfg(0.0, 2048))
    feedback: AgentCfg = field(default_factory=lambda: AgentCfg(0.2, 2048))
    json_retries: int = 2
    use_fewshot: bool = True         # verified examples in the creator / synthesizer / feedback prompts (agentic/fewshot)
    fewshot_holdout: list = field(default_factory=list)   # names / tasks to leave out (e.g. the task under test)
    generation_revision: int = 1     # 2: typed API notes and goal-specific motion guidance; 3: + trigger/space notes
    required_checks: list = field(default_factory=list)  # evaluator-owned; $main resolves to the main actor
    blueprints_file: str = ''        # JSON {"ids": [...]} dumped from the server: blueprint ids are checked statically            # re-ask when an answer is not valid JSON / has no code block

    # CARLA side
    carla_python: str = sys.executable
    carla_root: str = ''
    host: str = 'localhost'
    port: int = 2000
    tm_port: int = 8000
    render_timeout_s: float = 1800.0
    trim_frames: int = 20            # same spawn-settle trim as the dataset (trim_start.py)
    extra_render_args: list = field(default_factory=list)

    # loop budgets
    max_iterations: int = 4          # render -> audit -> revise rounds per idea
    max_repairs: int = 3             # static-check / crash repair attempts per round (no render cost)
    max_ideas: int = 2               # ideas tried before giving up on a spec

    # evidence for the auditor
    frames_per_clip: int = 6
    frame_width: int = 640
    nominal_frames: int = 3          # frames of the nominal twin (same instants) shown to check it stays normal
    zoom_strip_s: float = 0.0        # >0: each zoom is a 3-panel strip (t, t+x, t+2x) of one crop, to show motion
    observer_motion: bool = False    # blind observer told how to read strips and asked for moving/stationary
    judge_uses_checks: bool = False  # judge told the measured track checks decide motion/timing rules (iteration 4)

    # acceptance gates (programmatic; the auditor must also pass the clip)
    min_visible_s: float = 3.0       # main actor inside the requested camera's view for at least this long
    min_audit_score: float = 3.0     # mean of the auditor's 0-5 scores
    cctv_max_dist_m: float = 60.0    # the main actor counts as in the CCTV view only nearer than this (iteration 3: 40)

    # ablation switches (all on = the full system)
    use_static_check: bool = True    # off: generated code goes straight to CARLA
    use_auditor: bool = True         # off: accept on the programmatic gates alone
    use_feedback_agent: bool = True  # off: the auditor's issues go to the synthesizer verbatim
    blind_audit: bool = True         # off: one primed audit call that sees the intended story (ablation)
    audit_when_gates_fail: bool = False  # off: skip the VLM call when the numbers already show a failure

    def agent(self, role):
        return getattr(self, role)

    def to_json(self):
        return asdict(self)


def load_config(path=None):
    cfg = Config()
    if path:
        data = json.loads(Path(path).read_text())
        for f in fields(Config):
            if f.name in data:
                v = data[f.name]
                if isinstance(getattr(cfg, f.name), AgentCfg):
                    v = AgentCfg(**{**asdict(getattr(cfg, f.name)), **v})
                setattr(cfg, f.name, v)
    cfg.llm_url = os.environ.get('SENSEVAD_LLM_URL', cfg.llm_url)
    cfg.llm_model = os.environ.get('SENSEVAD_LLM_MODEL', cfg.llm_model)
    cfg.carla_python = os.environ.get('SENSEVAD_PY', cfg.carla_python)
    cfg.carla_root = os.environ.get('CARLA_ROOT', cfg.carla_root)
    return cfg
