"""The four agents. Each is one prompt + one parser around the same chat model; all state lives in the orchestrator.

  SceneCreator      spec -> ranked scene ideas (story for both variants, actors, place, key moment, label span)
  SceneSynthesizer  idea (+ revision instructions / error) -> a kit.Scene Python file
  Auditor (VLM)     frames from the requested camera(s) + metrics -> verdict, scores, issues
  FeedbackAgent     verdict + metrics + code -> route (code / concept / accept) + concrete revision instructions
"""
import json
import re

from . import knowledge as K
from .evidence import CHECK_METRICS, OPS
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

Every idea lists "checks": 2-5 measurable conditions on the simulator's actor tracks that must hold if the clip is
right (and checks the nominal twin must pass). They are evaluated after rendering and a failed check rejects the
clip, so make them necessary, not wishful. Metrics (role / other = actor role names; all measured from the trigger on):
{{CHECKS}}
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
   "feasibility_notes": "risks / approximations",
   "checks": [{"metric": "max_across_m", "role": "main_role_name", "op": ">=", "value": 6.0, "variant": "anomaly"},
              {"metric": "max_across_m", "role": "main_role_name", "op": "<=", "value": 1.5, "variant": "nominal"}]}
 ],
 "best": 0
}"""

# generation_revision 4: iteration 4 braking copied this example's checks verbatim (max_across_m >= 6 on a braking car,
# unpassable). Placeholders cannot be copied: an unknown metric is rejected by the validator and asked again.
CREATOR_SCHEMA_V4 = CREATOR_SCHEMA.replace(
    '[{"metric": "max_across_m", "role": "main_role_name", "op": ">=", "value": 6.0, "variant": "anomaly"},\n'
    '              {"metric": "max_across_m", "role": "main_role_name", "op": "<=", "value": 1.5, "variant": "nominal"}]',
    '[{"metric": "<a metric from the list that measures THIS anomaly>", "role": "<actor role>", "op": "<op>", '
    '"value": <number>, "variant": "anomaly"},\n'
    '              {"metric": "<a metric showing the nominal twin stays normal>", "role": "<actor role>", "op": "<op>", '
    '"value": <number>, "variant": "nominal"}]')
assert CREATOR_SCHEMA_V4 != CREATOR_SCHEMA

# cfg.grounded_checks (held-out set A, car_break_in): the creator wrote stopped_in_driving_lane_s for a person who must
# stay on the sidewalk, and the feedback then moved the person INTO the lane to satisfy it. Every check now quotes the
# request words it measures; checks whose quote is not in the request are dropped before any render.
CREATOR_SCHEMA_V7 = CREATOR_SCHEMA_V4.replace(
    '"value": <number>, "variant": "anomaly"}', '"value": <number>, "variant": "anomaly", '
    '"because": "<exact words of the anomaly rule this check measures>"}').replace(
    '"value": <number>, "variant": "nominal"}', '"value": <number>, "variant": "nominal", '
    '"because": "<exact words of the nominal rule this check measures>"}')
assert CREATOR_SCHEMA_V7.count('"because"') == 2


def _norm(t):
    return ' '.join(re.sub(r'[^a-z0-9 ]+', ' ', str(t).lower()).split())


def grounded(check, spec):
    """True when check['because'] quotes a rule of the check's variant: after dropping a rule label ('A2.', 'N1:')
    and splitting at ellipses, every fragment of >= 2 words is in one rule, with >= 3 words in all (set A v7: the
    creator wrote 'A2. The person runs... for at least ten metres')."""
    raw = re.sub(r'^\s*\(?[AN]\d+\)?[.:)]?\s*', '', str(check.get('because', '')), flags=re.I)
    frags = [_norm(f) for f in re.split(r'\.\.\.|\u2026', raw)]
    frags = [f for f in frags if len(f.split()) >= 2]
    rules = spec.nominal_rules if check.get('variant', 'anomaly') == 'nominal' else spec.anomaly_rules + [spec.title]
    return (sum(len(f.split()) for f in frags) >= 3
            and any(all(f in _norm(r) for f in frags) for r in rules))


class SceneCreator:
    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def propose(self, spec, n=None, previous=None, feedback=None):
        n = n or spec.num_ideas
        if self.cfg.generation_revision >= 2:
            n = min(n, self.cfg.max_ideas)
        schema = CREATOR_SCHEMA_V4 if self.cfg.generation_revision >= 4 else CREATOR_SCHEMA
        if getattr(self.cfg, 'grounded_checks', False):
            schema = CREATOR_SCHEMA_V7
        text = (f"User request:\n{spec.as_prompt()}\n\nExisting scenes you can build on (pick the closest as a code "
                f"example):\n{K.scene_catalog()}\n\nPropose {n} different ideas, best first, as JSON:\n{schema}")
        if self.cfg.use_fewshot:
            ex = K.idea_examples(self.cfg.fewshot_holdout)
            if ex:
                text += ('\n\nExamples of complete ideas for OTHER anomalies (their checks were verified on rendered '
                         'clips; follow the style, not the content):\n' + '\n'.join(json.dumps(e) for e in ex))
        if spec.name:
            text += f'\nUse the name "{spec.name}" for every idea.'
        if self.cfg.generation_revision >= 2:
            from .generation_v2 import contracts, motion_notes
            text += contracts(self.cfg) + motion_notes(spec, self.cfg.generation_revision)
        if previous:
            text += (f"\n\nA previous idea failed and must be revised at the concept level.\nPrevious idea:\n"
                     f"{json.dumps(previous, indent=1)}\nWhy it failed:\n{feedback}\nPropose ideas that avoid this.")
        hidden = set() if self.cfg.generation_revision >= 7 else {'down_s'}   # set A v7 assault: 'stays down 3 s'
        sys_txt = CREATOR_SYS.replace('{CHECKS}', '\n'.join(f'  {k}: {v}' for k, v in CHECK_METRICS.items()
                                                             if k not in hidden))
        msgs = [{'role': 'system', 'content': sys_txt}, user_message(text)]

        def ok(o):
            ideas = o.get('ideas')
            if not isinstance(ideas, list) or not ideas:
                return '"ideas" must be a non-empty list'
            if getattr(self.cfg, 'keep_valid_ideas', False):
                # held-out set A, fighting: the same answer three times at temperature 0 with ONE malformed idea
                # aborted the case although the first idea was complete; keep the valid ideas
                errs = [one(k, i) for k, i in enumerate(ideas)]
                if any(e is None for e in errs):
                    best = o.get('best', 0) if isinstance(o.get('best'), int) else 0
                    keep = [k for k, e in enumerate(errs) if e is None]
                    o['ideas'] = [ideas[k] for k in keep]
                    o['best'] = keep.index(best) if best in keep else 0
                    o['dropped_ideas'] = [e for e in errs if e]
                    return None
                return errs[0]
            for k, i in enumerate(ideas):
                e = one(k, i)
                if e:
                    return e
            return None

        def one(k, i):
            if not isinstance(i, dict):
                return f'idea {k} is not an object'
            if True:
                for f in ('name', 'anomaly_story', 'nominal_story', 'main_role', 'actors'):
                    if not i.get(f):
                        return f'idea {k} lacks "{f}"'
                roles = [a.get('role') for a in i['actors'] if isinstance(a, dict)]
                if i['main_role'] not in roles:
                    return f'idea {k}: main_role "{i["main_role"]}" is not one of its actors\' roles'
                dup = sorted({r for r in roles if roles.count(r) > 1})
                if dup:
                    return f'idea {k}: role names must be unique (number them, e.g. bystander_1, bystander_2): {dup}'
                chks = i.get('checks')
                if not isinstance(chks, list):
                    return f'idea {k}: "checks" must be a list'
                for c in chks:
                    if not isinstance(c, dict) or c.get('metric') not in CHECK_METRICS or c.get('metric') in hidden:
                        return f'idea {k}: check {c} uses an unknown metric (allowed: {sorted(set(CHECK_METRICS) - hidden)})'
                    if c.get('role') not in roles or (c['metric'].endswith('gap_m') and c.get('other') not in roles):
                        return f'idea {k}: check {c} names a role that is not one of the actors {roles}'
                    if c.get('op') not in OPS or not isinstance(c.get('value'), (int, float)):
                        return f'idea {k}: check {c} needs op in {sorted(OPS)} and a numeric value'
                    if c.get('variant', 'anomaly') not in ('anomaly', 'nominal'):
                        return f'idea {k}: check {c}: variant must be anomaly or nominal'
                if getattr(self.cfg, 'grounded_checks', False):
                    kept = [c for c in chks if grounded(c, spec)]
                    i['dropped_checks'] = [c for c in chks if not grounded(c, spec)]
                    i['checks'] = chks = kept
                vs = {c.get('variant', 'anomaly') for c in chks}
                if not {'anomaly', 'nominal'} <= vs:
                    if getattr(self.cfg, 'grounded_checks', False):
                        return (f'idea {k}: give at least one anomaly check and one nominal check whose "because" '
                                f'quotes the exact words of the rule it measures (anomaly rules for anomaly checks, '
                                f'nominal rules for nominal checks)')
                    return f'idea {k}: give at least one anomaly check and one nominal check'
            return None

        out = ask_json(self.llm, msgs, self.cfg.creator, 'creator', self.cfg.json_retries, ok,
                       salvage=salvage_ideas if getattr(self.cfg, 'keep_valid_ideas', False) else None)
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
- self.go(w, sign, d, v) moves a walker ALONG the road at kerb offset d; it never crosses the road, whatever d is.
- Crossing the road (needs ALLOW_STREET = True): each tick kit.walk(w, s.to_road_at(w.get_location()), v) moves
  a walker from its sidewalk toward and across the road; s.kerb_dist(loc) tells how far it is from the near kerb
  (positive = in the road); it has reached the far side when s.kerb_dist(loc) > s.road_width + 0.5.

Answer format:
1. PLAN: at most 12 short lines (outside any code block): phases, positions, speeds, when mark_start fires.
2. The complete file in ONE ```python block, 80-200 lines. Comments are at most one short line each; never
   deliberate or think aloud inside the code. When unsure, choose the simplest approach from the examples.
Nothing after the code block."""


class SceneSynthesizer:
    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def _base(self, spec, idea):
        ex_name, ex_src = K.example_source(idea.get('closest_existing_scene'))
        ctx = (f"# Toolkit reference\n{K.api_reference()}\n\n# Template scene (scene_template.py)\n```python\n"
               f"{K.template_source()}```\n")
        if ex_name != 'scene_template':
            ctx += f"\n# Closest existing scene ({ex_name}.py)\n```python\n{ex_src}```\n"
        if self.cfg.use_fewshot:
            pats = K.snippets(json.dumps(idea) + ' ' + spec.as_prompt(), self.cfg.fewshot_holdout)
            if self.cfg.generation_revision >= 2 and 'stop' in ' '.join(spec.anomaly_rules).lower():
                pats = [p for p in pats if p[0] != 'cross_road']  # full-road endpoint conflicts with a lane stop
            if pats:
                ctx += ('\n# Verified patterns (tested in CARLA: reuse them as they are, adapting names and values)\n'
                        + '\n\n'.join(f'## {t}\n{code}' for _, t, code in pats) + '\n')
        props = K.prop_list(self.cfg.blueprints_file)
        if props:
            ctx += f"\n# Prop blueprints on this server (use 'static.prop.<name>' exactly): {props}\n"
        task = (f"# Scene to write\nUser request:\n{spec.as_prompt()}\n\nDesign:\n{json.dumps(idea, indent=1)}\n\n"
                f"Class attribute NAME = CATEGORY = '{idea['name']}'. The main role must be tracked as "
                f"'{idea['main_role']}'. The anomaly must be clearly visible to the {spec.camera} camera.")
        if self.cfg.generation_revision >= 2:
            from .generation_v2 import contracts, motion_notes
            task += contracts(self.cfg) + motion_notes(spec, self.cfg.generation_revision)
        return [{'role': 'system', 'content': SYNTH_SYS}, user_message(ctx + '\n' + task)]

    def _ask(self, msgs, tag, max_tokens=None):
        """A failed answer is not appended to the conversation (a cut-off answer can be 30k characters and
        overflow the context): the same prompt is re-sent with a note on what went wrong."""
        last, base = '', list(msgs)
        for attempt in range(self.cfg.json_retries + 1):
            text = self.llm.chat(msgs, self.cfg.synthesizer.temperature, max_tokens or self.cfg.synthesizer.max_tokens,
                                 tag=f'{tag}:{attempt}', thinking=self.cfg.synthesizer.thinking)
            fin = getattr(self.llm, 'last_finish', None)
            cut = fin in ('length', 'loop')
            try:
                if cut:
                    raise ValueError('the answer was cut off at the token limit')
                return extract_python(text)
            except ValueError as e:
                last = str(e)
                note = ('Your previous answer got stuck repeating the same lines and was stopped. Write a SHORT plan '
                        'and compact code (80-200 lines, one-line comments, no deliberation inside the code).'
                        if fin == 'loop' else
                        'Your previous answer was cut off at the token limit because the code was too long / full of '
                        'deliberating comments. Write a SHORT plan and compact code (80-200 lines, one-line comments).'
                        if cut else 'Your previous answer had no ```python block. Give the PLAN, then the complete '
                                    'file in one ```python block.')
                msgs = base[:-1] + [_append_text(base[-1], '\n\nIMPORTANT: ' + note)]
        raise LLMError(f'{tag}: {last}')

    def write(self, spec, idea):
        return self._ask(self._base(spec, idea), 'synth')

    def _cap(self, code):
        """cfg.revise_token_cap: a revised file is about as long as the current one; held-out set A, car_on_sidewalk:
        a revision looped on one comment line to the 6144-token limit (half the case's output budget)."""
        if not getattr(self.cfg, 'revise_token_cap', False):
            return None
        return min(self.cfg.synthesizer.max_tokens, int(len(code) / 3.5 * 1.6) + 800)

    def repair(self, spec, idea, code, problems, kind='static'):
        what = {'static': 'The static checker rejected the code', 'code': 'The scene crashed while rendering',
                'no_output': 'The render produced no labels'}.get(kind, 'The code has problems')
        msgs = self._base(spec, idea) + [
            {'role': 'assistant', 'content': f'```python\n{code}```'},
            user_message(f"{what}:\n{problems}\n\nFix every problem. Keep everything else the same (same NAME, "
                         f"same random draws in the same order). Reply with the complete corrected file.")]
        return self._ask(msgs, f'repair_{kind}', self._cap(code))

    def revise(self, spec, idea, code, instructions):
        msgs = self._base(spec, idea) + [
            {'role': 'assistant', 'content': f'```python\n{code}```'},
            user_message("The clip was rendered and reviewed. Apply these revisions:\n"
                         + '\n'.join(f'- {x}' for x in instructions)
                         + "\n\nKeep the same NAME and the twin rules. Reply with the complete revised file.")]
        return self._ask(msgs, 'revise', self._cap(code))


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


DESCRIBE_SYS = """You describe images from a traffic simulator precisely and literally. In each image a red box marks one
actor (person, car, bicycle or prop); zoom images show that actor. For every image say WHERE the marked actor is (sidewalk,
kerb/edge of the road, in the road (which lane / middle), far sidewalk, not visible) and WHAT they do (standing,
walking along the sidewalk, crossing the road, running, lying, carrying something, ...). Mention any other clearly
visible event involving people (e.g. a car very close to a person). Say "unclear" rather than guessing. You are not
told what should happen. A single still image cannot establish motion, braking, or the duration of a stop;
say unclear when the sequence does not establish them. Reply with ONE JSON object only."""

DESCRIBE_SCHEMA = """{"images": [{"id": 1, "where": "...", "doing": "...", "other": "anything else notable or ''"}]}"""

# cfg.observer_motion (iteration 3b): Gemma-12B described a measured 5 s car stop as "driving" and a riding cyclist as
# "standing" in every image, even with motion strips; it must be asked explicitly to compare the three panels.
DESCRIBE_MOTION = """
Some images are STRIPS: three panels left to right, taken 0.5 s apart, showing the SAME fixed crop; the red box
stays where the actor was in the first panel. For a strip, compare the actor's position in the three panels against
fixed things (lane markings, kerb, poles): "moving" if it changes, "stationary" if it stays in the same place.
Do not infer motion from what the actor is (a car in a lane can be stopped; a person on a bicycle can be riding).
For a single image, motion is "unclear". Report it in the "motion" field, and describe the visible movement path
(straight, swerving, crossing the road, ...) in "doing"."""
DESCRIBE_SCHEMA_MOTION = ('{"images": [{"id": 1, "where": "...", "motion": "moving|stationary|unclear", '
                          '"doing": "...", "other": "anything else notable or \'\'"}]}')


# cfg.judge_uses_checks (iteration 4): the observer read measured stops as "driving" and a riding cyclist as "standing"
# from stills; the judge then vetoed clips whose motion the trajectory checks had verified. With this on, the checks
# are the evidence for motion and timing and the observer for what a frame shows.
CHECKS_SYS = """
Mechanical track checks computed from the simulator's ground-truth positions (every frame) are also given. They are
the authoritative evidence for motion, speed, braking, stops, weaving, durations and lane position."""
CHECKS_GUIDE = (
    'How to weigh the evidence: the observer saw single frames or short strips and cannot reliably judge motion, '
    'speed, braking, stops, weaving or how long something lasts. For those, use the mechanical checks: a rule about '
    'them passes when a PASSING check covers it and fails when a FAILING check covers it. Do not fail the clip, or '
    'lower its scores, because the observer\'s motion words (driving, standing, walking, ...) disagree with a passing '
    'check. Use the observations for what a frame does show: whether the marked actor is the right kind (car, person on '
    'a bicycle, pedestrian), where it is (lane, kerb, sidewalk), whether it is visible to the camera, and realism defects '
    '(floating, inside objects, stuck, walking into walls). A rule is "unclear" only when neither a check nor the '
    'observations cover it. If any track check FAILS, the verdict is "fail".')
# iteration 5: the twin judge rejected a pedestrian measured 100% on the sidewalk (0.00 s in the road; frames confirm
# it) because the observer wrote "crossing the road" for two stills.
TWIN_CHECKS_GUIDE = (
    'Where an observation about position or motion (crossing, in the road, stopping, weaving) disagrees with a PASSING '
    'track check, the track check is right and the observation is a misreading of a still image: do not count it as '
    'unusual behaviour. Answer false only for unusual behaviour the checks do not measure, or when a check FAILS.')


def _objects(text, start=0):
    """Balanced {...} spans at the top level after `start`, respecting JSON strings."""
    out, depth, k0, in_str, esc = [], 0, None, False, False
    for k in range(start, len(text)):
        c = text[k]
        if in_str:
            esc = (c == '\\') and not esc
            if c == '"' and not esc:
                in_str = False
            elif c != '\\':
                esc = False
            continue
        if c == '"':
            in_str = True
        elif c == '{':
            if depth == 0:
                k0 = k
            depth += 1
        elif c == '}' and depth:
            depth -= 1
            if depth == 0:
                out.append(text[k0:k + 1])
    return out


def salvage_ideas(text):
    """Creator answer with broken outer JSON (set A v7: '}, "best": 0 } ]' closed in the wrong order, the same way on
    three tries): collect every complete idea object after '"ideas"'."""
    k = text.find('"ideas"')
    if k < 0:
        return None
    b = text.find('[', k)
    ideas = []
    for span in _objects(text, b + 1 if b >= 0 else k):
        try:
            d = json.loads(span)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and d.get('name') and d.get('actors'):
            ideas.append(d)
    return {'ideas': ideas, 'best': 0} if ideas else None


def salvage_images(text):
    """Iteration 5: the observer wrote 20 valid {"id": ...} entries but closed the array after each one ("]}" per
    line), three times identically. Collect every flat object that has an "id"."""
    items = []
    for m in re.finditer(r'\{[^{}]*"id"[^{}]*\}', text):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            items.append(d)
    return {'images': items} if items else None


class Auditor:
    """Two stages (cfg.blind_audit): a blind observer describes the marked person in each image without knowing
    the intended story (prevents the model from narrating the plan instead of reading the pixels), then a judge
    compares those descriptions + the simulator measurements + the track checks against the user's rules.
    With blind_audit off, one call sees the story and the images (the original, primed audit: an ablation)."""

    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    @staticmethod
    def _ok(o):
        sc = o.get('scores')
        if not isinstance(sc, dict) or any(k not in sc for k in SCORE_KEYS):
            return f'"scores" must have {SCORE_KEYS}'
        if o.get('verdict') not in ('pass', 'fail'):
            return '"verdict" must be "pass" or "fail"'
        return None

    def describe(self, frames):
        """frames: [{'neutral': caption without story, 'path': image}] -> list of descriptions (same order)."""
        imgs = [(f"Image {k + 1}: {f['neutral']}", f['path']) for k, f in enumerate(frames)]
        motion = getattr(self.cfg, 'observer_motion', False)
        schema = DESCRIBE_SCHEMA_MOTION if motion else DESCRIBE_SCHEMA
        msg = _interleave(f'{len(frames)} images follow.', imgs, f'\n\nAnswer with JSON:\n{schema}')

        def ok(o):
            im = o.get('images')
            return None if isinstance(im, list) and len(im) >= max(1, len(frames) - 1) else \
                f'"images" must describe all {len(frames)} images'

        out = ask_json(self.llm, [{'role': 'system', 'content': DESCRIBE_SYS + (DESCRIBE_MOTION if motion else '')}, msg],
                       self.cfg.auditor, 'describe', self.cfg.json_retries, ok, salvage=salvage_images)
        by_id = {int(d.get('id', k + 1)): d for k, d in enumerate(out['images']) if isinstance(d, dict)}
        return [by_id.get(k + 1, {'where': 'unclear', 'doing': 'not described'}) for k in range(len(frames))]

    def _twin_call(self, spec, idea, nl, nch, use_checks):
        rules = '\n'.join(spec.nominal_rules) or 'nothing unusual happens; people behave normally'
        q = (f"Nominal-twin rules:\n{rules}\nUnusual behaviour that must NOT appear: {idea['anomaly_story']}\n\n"
             + ("Track checks of this clip, measured from the simulator's ground truth (authoritative for "
                "motion, stops and lane position; the observer saw only stills):\n"
                + '\n'.join(f"- {'PASS' if c['ok'] else 'FAIL'}: {c['message']}" for c in nch) + '\n\n'
                if use_checks and nch else '') +
             "An observer described the main actor in frames of this clip:\n" + '\n'.join(nl) +
             ('\n\n' + TWIN_CHECKS_GUIDE if use_checks and nch else '') +
             '\n\nDo the observations satisfy the nominal rules, with none of the unusual behaviour? Answer '
             'with JSON: {"nominal_clean": true|false, "reason": "..."}')
        return ask_json(self.llm, [{'role': 'user', 'content': q}], self.cfg.auditor, 'twin',
                        self.cfg.json_retries, lambda o: None if isinstance(o.get('nominal_clean'), bool)
                        else '"nominal_clean" must be true or false')

    def twin_only(self, spec, idea, prior, nominal_frames, nchecks):
        """cfg.twin_only_final: the anomaly clip already passed its audit; describe only the nominal frames and ask
        the twin question (2 calls instead of 3). Held-out set A, chasing: the full re-audit ran out of the 12-call
        budget on its last call, after the anomaly had passed and the twin had rendered."""
        use_checks = getattr(self.cfg, 'judge_uses_checks', False) and bool(nchecks)
        desc = self.describe(nominal_frames)
        nl = [f"- NOMINAL twin {f['caption']}: where = {d.get('where')}; "
              + (f"motion = {d.get('motion')}; " if d.get('motion') else '') + f"doing = {d.get('doing')}"
              + (f"; other = {d['other']}" if d.get('other') else '') for f, d in zip(nominal_frames, desc)]
        tw = self._twin_call(spec, idea, nl, nchecks, use_checks)
        out = dict(prior)
        out['nominal_clean'], out['twin_reason'] = tw['nominal_clean'], tw.get('reason', '')
        out['nominal_descriptions'] = desc
        if any(not c['ok'] for c in nchecks):
            out['verdict'] = 'fail'
        return out

    def audit(self, spec, idea, metrics, frames, nominal_frames=(), checks=()):
        """frames / nominal_frames: [{'caption', 'neutral', 'path'}]; checks: evaluated track checks."""
        head = (f"User request:\n{spec.as_prompt()}\n\nIntended anomaly: {idea['anomaly_story']}\n"
                f"Intended nominal twin: {idea['nominal_story']}\nMain actor role: {idea['main_role']}\n\n"
                f"Simulator measurements:\n{json.dumps(metrics, indent=1)}\n\n"
                f"Track checks (computed from the simulator ground truth):\n"
                + ('\n'.join(f"- {'PASS' if c['ok'] else 'FAIL'}: {c['message']} ({c['check'].get('variant', 'anomaly')})"
                             for c in checks) or '- none') + '\n\n')
        tail = f'\n\nAnswer with JSON:\n{AUDIT_SCHEMA}'
        use_checks = getattr(self.cfg, 'judge_uses_checks', False) and bool(checks)
        system = AUDIT_SYS + (CHECKS_SYS if use_checks else '')
        if use_checks:
            head += CHECKS_GUIDE + '\n\n'
        if not self.cfg.blind_audit:
            imgs = [(f['caption'], f['path']) for f in frames]
            if nominal_frames:
                imgs.append(('NOMINAL twin frames follow (same instants; nothing unusual should happen):', None))
                imgs += [(f['caption'], f['path']) for f in nominal_frames]
            msg = _interleave(head + f'ANOMALY clip frames follow ({len(frames)}).', imgs, tail)
            out = ask_json(self.llm, [{'role': 'system', 'content': system}, msg], self.cfg.auditor, 'audit',
                           self.cfg.json_retries, self._ok)
        else:
            allf = list(frames) + list(nominal_frames)
            desc = self.describe(allf)
            lines = []
            for k, (f, d) in enumerate(zip(allf, desc)):
                tag = 'ANOMALY clip' if k < len(frames) else 'NOMINAL twin'
                lines.append(f"- {tag} {f['caption']}: where = {d.get('where')}; "
                             + (f"motion = {d.get('motion')}; " if d.get('motion') else '') + f"doing = {d.get('doing')}"
                             + (f"; other = {d['other']}" if d.get('other') else ''))
            judge = ('Judge the clip from these descriptions, the measurements and the track checks, weighing them as '
                     'explained above. If together they do not show the anomalous behaviour, or any track check FAILS, '
                     'the verdict is "fail".' if use_checks else
                     'Judge the clip from these descriptions and the measurements only. If they do not show the '
                     'anomalous behaviour, or any track check FAILS, the verdict is "fail".')
            text = (head + 'An independent observer, who was NOT told what should happen, described the marked main '
                    'actor in each sampled frame:\n' + '\n'.join(lines) + '\n\n' + judge
                    + ' Use frame_notes to restate the observations, not the plan.')
            out = ask_json(self.llm, [{'role': 'system', 'content': system}, user_message(text + tail)],
                           self.cfg.auditor, 'audit', self.cfg.json_retries, self._ok)
            out['blind_descriptions'] = desc
            if nominal_frames:                   # the twin judged on its own: in one long list the judge mixed them up
                nch = [c for c in checks if c['check'].get('variant') == 'nominal']
                tw = self._twin_call(spec, idea, lines[len(frames):], nch, use_checks)
                out['nominal_clean'], out['twin_reason'] = tw['nominal_clean'], tw.get('reason', '')
        decide_rules_from_checks(out, checks, getattr(self.cfg, 'rule_checks', None))
        out['mean_score'] = round(sum(float(out['scores'][k]) for k in SCORE_KEYS) / len(SCORE_KEYS), 2)
        if any(not c['ok'] for c in checks):
            out['verdict'] = 'fail'
        if any(str(v).lower() in ('fail', 'unclear') for v in (out.get('rules') or {}).values()):
            out['verdict'] = 'fail'
        return out


def decide_rules_from_checks(out, checks, rule_checks):
    """Rules fully measured by contract checks are decided by them: all covering checks present and passing -> pass,
    any failing -> fail; a rule whose checks were not evaluated (e.g. N1 before the twin is rendered) keeps the judge's
    value. When any rule is decided by checks, rule_compliance becomes 5 x the share of passing rules (iteration 5d:
    the judge marked every rule pass and scored rule_compliance 1). Changes go to out['rule_overrides'] as
    {rule: [judge, measured]}."""
    rules = out.get('rules')
    if not rule_checks or not isinstance(rules, dict):
        return
    changed, decided = {}, 0
    for rid, metrics in rule_checks.items():
        variant = 'nominal' if rid.upper().startswith('N') else 'anomaly'
        cov = [c for c in checks if c['check'].get('metric') in metrics
               and c['check'].get('variant', 'anomaly') == variant]
        if not cov or {c['check'].get('metric') for c in cov} != set(metrics):
            continue
        val = 'pass' if all(c['ok'] for c in cov) else 'fail'
        decided += 1
        judge = str(rules.get(rid, '')).lower()
        if judge != val:
            changed[rid] = [judge or None, val]
            rules[rid] = val
    if changed:
        out['rule_overrides'] = changed
    if decided:
        ok = sum(1 for v in rules.values() if str(v).lower() == 'pass')
        out.setdefault('scores', {})['rule_compliance'] = round(5 * ok / max(1, len(rules)))


def _append_text(msg, extra):
    c = msg['content']
    if isinstance(c, str):
        return {'role': msg['role'], 'content': c + extra}
    return {'role': msg['role'], 'content': list(c) + [{'type': 'text', 'text': extra}]}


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
Read "main_actor_motion_after_trigger" first: it says where the main actor really went (along_m / across_m =
metres moved along / across the road since the trigger) and "scene_status_log" says which phase the scene was in.
If the actor never did the anomalous movement, fix the movement code before any threshold. self.go() only moves
along the road; crossing needs kit.walk(w, self.site.to_road_at(w.get_location()), v) with ALLOW_STREET = True.
Typical fixes: anomaly too early/late -> change key() or the drawn delays; actor not in view -> move it closer to
the ego's lane / nearer side, start it later, use CCTV_FROM, widen cctv_focus(); label misaligned -> move
mark_start(); stuck people -> keep d inside site.walk_w, avoid walking into each other; nothing unusual visible ->
make the anomalous behaviour bigger and longer.
Each instruction must name the method and the exact change (numbers when possible). Reply with ONE JSON object."""

FEEDBACK_SCHEMA = """{"route": "code|concept", "diagnosis": "root cause in one or two sentences",
 "instructions": ["method(): exact change", "..."]}"""

# set-A held-out improvements (cfg.lane_timeline / cfg.feedback_can_drop_checks)
FEEDBACK_LANES = """
"lane_timeline" lists, per actor, which map surface it was on (Sidewalk / Shoulder = kerb strip / Driving lane /
off-map), from when to when after the trigger, and how far it had travelled. Use it to find WHEN and WHERE an actor
left the surface the request needs, and fix the cause at that moment (its path, heading, speed or travel distance);
do not only shift a constant offset if the actor drifted away gradually while moving."""

FEEDBACK_TRAVEL = """
Compare each actor's distance travelled with (a) what the code plans (speed x duration of each phase) and (b) the
site, which is only about 50 m long (a_min..a_max). Far more travel than planned means the actor keeps moving after its
phase ends (a walker keeps its last walk command until kit.stand) or moves much too fast; far beyond the site, the
sidewalk/road frame no longer fits. Fix that first."""

FEEDBACK_RELAX = """
If a FAILING design check uses a threshold the user's request never states (the request gives no such number) and the
clip otherwise shows the requested behaviour, you may relax it in "wrong_checks" with "relax_to": a value that the
measured number passes, at most 30% looser. Never relax a number that appears in the request.
A check whose METRIC cannot measure the behaviour in this scene (it reads the same impossible value, e.g. 0, in every
round although the behaviour happens) may be listed in "wrong_checks" with "contradicts" quoting the rule it was meant
to measure; describe in "instructions" which metric would measure it."""

FEEDBACK_CHECKS = """
The design's own "checks" were written by another model and can be wrong. If a FAILING check contradicts the user's
request (the request asks for the opposite, or the check measures something the request does not ask for), list it
in "wrong_checks" with the request sentence it contradicts, quoted exactly. Never list a check only because it is hard
to pass. The clip is then judged again without that check; it still has to pass every other check and the video
audit."""

FEEDBACK_HISTORY = """
"check_history" gives each check's value in every round so far. A FAILING value marked UNCHANGED after a code revision
means the change did not touch what the check measures: either change the mechanism that produces it, or, if the check
does not fit the request (wrong threshold, or a metric that cannot measure this behaviour), list it in "wrong_checks"."""

FEEDBACK_SCHEMA_CHECKS = """{"route": "code|concept", "diagnosis": "root cause in one or two sentences",
 "instructions": ["method(): exact change", "..."],
 "wrong_checks": [{"metric": "...", "role": "...", "variant": "anomaly|nominal", "contradicts": "exact quote"}]}"""
FEEDBACK_SCHEMA_RELAX = """{"route": "code|concept", "diagnosis": "root cause in one or two sentences",
 "instructions": ["method(): exact change", "..."],
 "wrong_checks": [{"metric": "...", "role": "...", "variant": "anomaly|nominal",
                   "contradicts": "exact quote (to drop the check)", "relax_to": "number (to relax it instead)"}]}"""


class FeedbackAgent:
    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg

    def _examples(self):
        if not self.cfg.use_fewshot:
            return ''
        ex = K.feedback_examples(self.cfg.fewshot_holdout)
        if not ex:
            return ''
        return ('\nWorked examples of earlier failures (symptoms -> answer):\n'
                + '\n'.join(f"- symptoms: {e['symptoms']}\n  code: {e['code_excerpt']!r}\n  answer: {json.dumps(e['answer'])}"
                             for e in ex) + '\n')

    def advise(self, spec, idea, code, audit, metrics, history=()):
        past = '\n'.join(f"- round {h['iteration']}: {h.get('diagnosis', '')}" for h in history if h.get('diagnosis'))
        text = (f"User request:\n{spec.as_prompt()}\n\nDesign:\n{json.dumps(idea, indent=1)}\n\nScene code:\n```python\n"
                f"{code}```\n\nSimulator measurements:\n{json.dumps(metrics, indent=1)}\n\nAudit:\n"
                f"{json.dumps({k: v for k, v in audit.items() if k != 'frame_notes'}, indent=1)}\n"
                f"Audit frame notes: {json.dumps(audit.get('frame_notes', []))}\n"
                + (f"\nEarlier rounds:\n{past}\n" if past else '') + self._examples() + f"\nAnswer with JSON:\n{FEEDBACK_SCHEMA}")

        def ok(o):
            if o.get('route') not in ('code', 'concept'):
                return '"route" must be "code" or "concept"'
            if not isinstance(o.get('instructions'), list) or not o['instructions']:
                return '"instructions" must be a non-empty list'
            return None

        system = FEEDBACK_SYS
        if getattr(self.cfg, 'lane_timeline', False):
            system += FEEDBACK_LANES
        if getattr(self.cfg, 'feedback_travel', False):
            system += FEEDBACK_TRAVEL
        if getattr(self.cfg, 'relax_invented_thresholds', False):
            system += FEEDBACK_RELAX
        if getattr(self.cfg, 'check_history', False):
            system += FEEDBACK_HISTORY
        if getattr(self.cfg, 'feedback_can_drop_checks', False):
            system += FEEDBACK_CHECKS
            schema = FEEDBACK_SCHEMA_RELAX if getattr(self.cfg, 'relax_invented_thresholds', False) else FEEDBACK_SCHEMA_CHECKS
            text = text.replace(f"\nAnswer with JSON:\n{FEEDBACK_SCHEMA}", f"\nAnswer with JSON:\n{schema}")
        return ask_json(self.llm, [{'role': 'system', 'content': system}, user_message(text)],
                        self.cfg.feedback, 'feedback', self.cfg.json_retries, ok)
