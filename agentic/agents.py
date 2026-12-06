"""The four agents. Each is one prompt + one parser around the same chat model; all state lives in the orchestrator.

  SceneCreator      spec -> ranked scene ideas (story for both variants, actors, place, key moment, label span)
  SceneSynthesizer  idea (+ revision instructions / error) -> a kit.Scene Python file
  Auditor (VLM)     frames from the requested camera(s) + metrics -> verdict, scores, issues
  FeedbackAgent     verdict + metrics + code -> route (code / concept / accept) + concrete revision instructions
"""
import json

from . import knowledge as K
from .llm import ask_json, extract_python, user_message, LLMError

SCORE_KEYS = ('rule_compliance', 'anomaly_visible', 'realism', 'label_alignment')

LIMITS = """Simulator limits (CARLA prebuilt, scripted with the kit toolkit):
- People: adult/child walkers (52 skins, 2 police skins), walking/jogging/running, standing, facing; scripted
  falls (kit.Fall), one adult carrying a child (kit.Carry), staggering (kit.sway). NO ragdoll, NO arm/hand/bone
  animation (nobody can wave, punch, point, hug, sit, kneel, climb or open doors), NO animals, NO speech/sound.
- Props (collisions off, carried with kit.PropOnHand, put down or dropped with kit.Lower): briefcase,
  shoppingbag, plasticbag, travelcase, guitarcase, box01-03, and other static.prop.* items.
- Vehicles: cars and 3 bicycle models; scripted or autopilot; no physics contact between a moving car and a
  walker (impacts are scripted). The ego car always drives past the site; a fixed pole CCTV camera films it.
- Sites: a straight-ish road with sidewalks in Town10HD, Town01, Town02, Town03, Town05 (site chosen by seed).
- Everything must be visible from a car on the road or a pole camera within ~40 m, during ~10-30 s."""


# ── Scene creator ────────────────────────────────────────────────────────────

CREATOR_SYS = f"""You design short traffic-scene video clips for a video anomaly detection dataset, rendered with the
CARLA simulator. Every design has an ANOMALY clip and a NOMINAL twin: the same people, places, props and timing,
where the unusual thing simply does not happen and everyone behaves normally.

{LIMITS}

Design scenes that satisfy every user rule AND are achievable with these limits; if a rule asks for something
impossible (e.g. a gesture), say how you approximate it in "feasibility_notes". Prefer simple, clearly visible
events with 2-5 scripted people. Reply with ONE JSON object only."""

CREATOR_SCHEMA = """{
 "ideas": [
  {"name": "snake_case_label",
   "anomaly_story": "2-4 sentences: who does what, where, in what order",
   "nominal_story": "2-3 sentences: same people/props/places, ordinary behaviour",
   "actors": [{"role": "short_role_name", "kind": "adult|child|police|car|bike|prop", "detail": "..."}],
   "place": "near_sidewalk|far_sidewalk|street|crossing",
   "key_moment": "the single instant that makes the clip anomalous",
   "label_start": "the event that starts the anomaly label",
   "label_end": "the event that ends it, or 'end of clip'",
   "main_role": "the role the camera must see (one of the actors' roles)",
   "closest_existing_scene": "one name from the catalog",
   "kit_tools": ["kit helpers you expect to need"],
   "rule_coverage": {"A1": "how the idea satisfies rule A1", "...": "..."},
   "feasibility_notes": "risks / approximations"}
 ],
 "best": 0
}"""


class SceneCreator:
    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def propose(self, spec, n=None, previous=None, feedback=None):
        n = n or spec.num_ideas
        text = (f"User request:\n{spec.as_prompt()}\n\nExisting scenes you can build on (pick the closest as a code "
                f"example):\n{K.scene_catalog()}\n\nPropose {n} different ideas, best first, as JSON:\n{CREATOR_SCHEMA}")
        if spec.name:
            text += f'\nUse the name "{spec.name}" for every idea.'
        if previous:
            text += (f"\n\nA previous idea failed and must be revised at the concept level.\nPrevious idea:\n"
                     f"{json.dumps(previous, indent=1)}\nWhy it failed:\n{feedback}\nPropose ideas that avoid this.")
        msgs = [{'role': 'system', 'content': CREATOR_SYS}, user_message(text)]

        def ok(o):
            ideas = o.get('ideas')
            if not isinstance(ideas, list) or not ideas:
                return '"ideas" must be a non-empty list'
            for k, i in enumerate(ideas):
                for f in ('name', 'anomaly_story', 'nominal_story', 'main_role', 'actors'):
                    if not i.get(f):
                        return f'idea {k} lacks "{f}"'
                if i['main_role'] not in [a.get('role') for a in i['actors'] if isinstance(a, dict)]:
                    return f'idea {k}: main_role "{i["main_role"]}" is not one of its actors\' roles'
            return None

        out = ask_json(self.llm, msgs, self.cfg.creator, 'creator', self.cfg.json_retries, ok)
        ideas = out['ideas']
        best = out.get('best', 0) if isinstance(out.get('best'), int) and 0 <= out.get('best', 0) < len(ideas) else 0
        ideas.insert(0, ideas.pop(best))
        for i in ideas:
            i['name'] = spec.name or _snake(i['name'])
        return ideas


def _snake(s):
    import re
    s = re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')
    return ('gen_' + s if not s[:1].isalpha() else s)[:40] or 'gen_scene'


# ── Scene synthesizer ────────────────────────────────────────────────────────

SYNTH_SYS = """You write CARLA scene scripts for the SENSE-VAD toolkit (Python, module `kit`). A scene is ONE class that
subclasses kit.Scene and ends with `if __name__ == '__main__': kit.run(<Class>)`. kit.run() already does the CLI,
site, weather, ego car, traffic, cameras, recording and labels: you only write the actors and their timeline.

Hard rules:
- Imports: only `import carla`, `import math`, `import kit`, `import scene_utils as su`.
- Use ONLY helpers that exist in the reference below (kit.*, su.*, self.site.*, self.ctx.*). Do not invent APIs.
- ALL random values are drawn in randomize() from self.rng, in a fixed order, never depending on self.anomaly.
  setup()/update() reuse those values. Idle motion uses kit.Idler / kit.Fidget with integer seeds.
- Only update() branches on self.anomaly. Both variants spawn the same actors at the same places.
- Durations in ticks: self.ctx.ticks(seconds). No sleeps, no loops that wait.
- update(self, i, t): t is None before the trigger; return a short status string every call.
- Call self.mark_start(i) when the anomaly becomes visible (and self.mark_end(i) if it ends before the clip).
- key() returns (seconds after the trigger, along-position a) of the key moment, computed from the drawn values.
- cctv_focus() returns (a_lo, a_hi, d_lo, d_hi) covering the whole event.
- Positions use the site frame: self.site.at(a, d). Sidewalk d < 0, clamp with d = max(d, -(self.site.walk_w - 0.25)).
- Set self.tracked = [(role, actor), ...] in setup(); include the main role under exactly that name.
- Pedestrians stay on the sidewalk unless ALLOW_STREET = True is needed.

Reply with the complete file in ONE ```python block, then nothing else."""


class SceneSynthesizer:
    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def _base(self, spec, idea):
        ex_name, ex_src = K.example_source(idea.get('closest_existing_scene'))
        ctx = (f"# Toolkit reference\n{K.api_reference()}\n\n# Template scene (scene_template.py)\n```python\n"
               f"{K.template_source()}```\n")
        if ex_name != 'scene_template':
            ctx += f"\n# Closest existing scene ({ex_name}.py)\n```python\n{ex_src}```\n"
        task = (f"# Scene to write\nUser request:\n{spec.as_prompt()}\n\nDesign:\n{json.dumps(idea, indent=1)}\n\n"
                f"Class attribute NAME = CATEGORY = '{idea['name']}'. The main role must be tracked as "
                f"'{idea['main_role']}'. The anomaly must be clearly visible to the {spec.camera} camera.")
        return [{'role': 'system', 'content': SYNTH_SYS}, user_message(ctx + '\n' + task)]

    def _ask(self, msgs, tag):
        last = ''
        for attempt in range(self.cfg.json_retries + 1):
            text = self.llm.chat(msgs, self.cfg.synthesizer.temperature, self.cfg.synthesizer.max_tokens,
                                 tag=f'{tag}:{attempt}', thinking=self.cfg.synthesizer.thinking)
            try:
                return extract_python(text)
            except ValueError as e:
                last = str(e)
                msgs = msgs + [{'role': 'assistant', 'content': text},
                               {'role': 'user', 'content': 'Reply with the complete file in one ```python block.'}]
        raise LLMError(f'{tag}: {last}')

    def write(self, spec, idea):
        return self._ask(self._base(spec, idea), 'synth')

    def repair(self, spec, idea, code, problems, kind='static'):
        what = {'static': 'The static checker rejected the code', 'code': 'The scene crashed while rendering',
                'no_output': 'The render produced no labels'}.get(kind, 'The code has problems')
        msgs = self._base(spec, idea) + [
            {'role': 'assistant', 'content': f'```python\n{code}```'},
            user_message(f"{what}:\n{problems}\n\nFix every problem. Keep everything else the same (same NAME, "
                         f"same random draws in the same order). Reply with the complete corrected file.")]
        return self._ask(msgs, f'repair_{kind}')

    def revise(self, spec, idea, code, instructions):
        msgs = self._base(spec, idea) + [
            {'role': 'assistant', 'content': f'```python\n{code}```'},
            user_message("The clip was rendered and reviewed. Apply these revisions:\n"
                         + '\n'.join(f'- {x}' for x in instructions)
                         + "\n\nKeep the same NAME and the twin rules. Reply with the complete revised file.")]
        return self._ask(msgs, 'revise')


# ── Auditor (vision) ─────────────────────────────────────────────────────────

AUDIT_SYS = """You are a strict quality auditor for a synthetic video anomaly dataset rendered in the CARLA simulator.
You see frames sampled from a rendered clip, each with a caption (camera, time relative to the labelled anomaly
start, whether the main actor is in the camera's view according to the simulator). Judge ONLY what is visible.
Simulator look (game graphics, stiff bodies, no facial expressions) is expected and is not a defect.
Defects: the anomaly is not visible or not recognisable; it does not satisfy the user's rules; people stuck,
frozen, floating, inside objects or walking into walls; props floating or in the wrong place; the labelled start
does not match when the anomaly becomes visible; anything unusual happening in the nominal twin.
Reply with ONE JSON object only."""

AUDIT_SCHEMA = """{
 "frame_notes": ["one short note per frame, in order"],
 "scores": {"rule_compliance": 0-5, "anomaly_visible": 0-5, "realism": 0-5, "label_alignment": 0-5},
 "rules": {"A1": "pass|fail|unclear", "...": "..."},
 "issues": [{"severity": "major|minor", "category": "visibility|behavior|rules|realism|timing|camera|nominal",
             "description": "what is wrong, in which frames"}],
 "nominal_clean": true,
 "verdict": "pass|fail",
 "summary": "one or two sentences"
}"""


class Auditor:
    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def audit(self, spec, idea, metrics, frames, nominal_frames=()):
        """frames / nominal_frames: [(caption, path)]."""
        text = (f"User request:\n{spec.as_prompt()}\n\nIntended anomaly: {idea['anomaly_story']}\n"
                f"Intended nominal twin: {idea['nominal_story']}\nMain actor role: {idea['main_role']}\n\n"
                f"Simulator measurements:\n{json.dumps(metrics, indent=1)}\n\n"
                f"ANOMALY clip frames follow ({len(frames)}).")
        imgs = list(frames)
        if nominal_frames:
            imgs.append(('NOMINAL twin frames follow (same instants; nothing unusual should happen):', None))
            imgs += list(nominal_frames)
        msg = _interleave(text, imgs, f'\n\nAnswer with JSON:\n{AUDIT_SCHEMA}')

        def ok(o):
            sc = o.get('scores')
            if not isinstance(sc, dict) or any(k not in sc for k in SCORE_KEYS):
                return f'"scores" must have {SCORE_KEYS}'
            if o.get('verdict') not in ('pass', 'fail'):
                return '"verdict" must be "pass" or "fail"'
            return None

        out = ask_json(self.llm, [{'role': 'system', 'content': AUDIT_SYS}, msg], self.cfg.auditor, 'audit',
                       self.cfg.json_retries, ok)
        out['mean_score'] = round(sum(float(out['scores'][k]) for k in SCORE_KEYS) / len(SCORE_KEYS), 2)
        return out


def _interleave(text, imgs, tail):
    from .llm import image_part
    parts = [{'type': 'text', 'text': text}]
    for cap, p in imgs:
        parts.append({'type': 'text', 'text': cap})
        if p is not None:
            parts.append(image_part(p))
    parts.append({'type': 'text', 'text': tail})
    return {'role': 'user', 'content': parts}


# ── Feedback ─────────────────────────────────────────────────────────────────

FEEDBACK_SYS = """You turn a video audit into concrete changes to a CARLA scene script (kit toolkit). You see the scene
code, the audit and the simulator measurements. Decide the route:
- "code": the idea is fine, the code needs changes (timing, positions, speeds, visibility, label marks, behaviour).
- "concept": the idea itself cannot satisfy the rules with this simulator, or failed twice the same way: rethink it.
Typical fixes: anomaly too early/late -> change key() or the drawn delays; actor not in view -> move it closer to
the ego's lane / nearer side, start it later, use CCTV_FROM, widen cctv_focus(); label misaligned -> move
mark_start(); stuck people -> keep d inside site.walk_w, avoid walking into each other; nothing unusual visible ->
make the anomalous behaviour bigger and longer.
Each instruction must name the method and the exact change (numbers when possible). Reply with ONE JSON object."""

FEEDBACK_SCHEMA = """{"route": "code|concept", "diagnosis": "root cause in one or two sentences",
 "instructions": ["method(): exact change", "..."]}"""


class FeedbackAgent:
    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def advise(self, spec, idea, code, audit, metrics, history=()):
        past = '\n'.join(f"- round {h['iteration']}: {h.get('diagnosis', '')}" for h in history if h.get('diagnosis'))
        text = (f"User request:\n{spec.as_prompt()}\n\nDesign:\n{json.dumps(idea, indent=1)}\n\nScene code:\n```python\n"
                f"{code}```\n\nSimulator measurements:\n{json.dumps(metrics, indent=1)}\n\nAudit:\n"
                f"{json.dumps({k: v for k, v in audit.items() if k != 'frame_notes'}, indent=1)}\n"
                f"Audit frame notes: {json.dumps(audit.get('frame_notes', []))}\n"
                + (f"\nEarlier rounds:\n{past}\n" if past else '') + f"\nAnswer with JSON:\n{FEEDBACK_SCHEMA}")

        def ok(o):
            if o.get('route') not in ('code', 'concept'):
                return '"route" must be "code" or "concept"'
            if not isinstance(o.get('instructions'), list) or not o['instructions']:
                return '"instructions" must be a non-empty list'
            return None

        return ask_json(self.llm, [{'role': 'system', 'content': FEEDBACK_SYS}, user_message(text)],
                        self.cfg.feedback, 'feedback', self.cfg.json_retries, ok)
