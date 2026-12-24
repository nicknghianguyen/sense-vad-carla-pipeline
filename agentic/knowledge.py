"""What the agents know about the toolkit, read live from the repo (docs + code) so it never drifts from kit.py.

- api_reference(): HOW_TO_CREATE_SCENES.md sections 4, 6, 7, 13 (concepts, Scene class, kit reference, pitfalls)
- scene_catalog(): one line per existing kit scene (docstring headline) - lets the creator pick a close example
- example_source(name): the code of an existing scene, used as the synthesizer's in-context example
"""
import ast
import re
from pathlib import Path
from functools import lru_cache

from .config import REPO, SCENES

STANDALONE = {'av_dead_end', 'child_chase_game'}          # own loops, not kit.Scene: poor examples
NOT_SCENES = {'kit', 'scene_utils', 'extras', 'multi_scene'}
SECTIONS = ('4', '6', '7', '13')


@lru_cache()
def api_reference():
    text = (REPO / 'docs' / 'HOW_TO_CREATE_SCENES.md').read_text()
    parts = re.split(r'(?m)^(?=## \d+\. )', text)
    keep = [p.strip() for p in parts if re.match(r'## (\d+)\.', p) and re.match(r'## (\d+)\.', p).group(1) in SECTIONS]
    return '\n\n'.join(keep)


@lru_cache()
def kit_scenes():
    out = {}
    for p in sorted(SCENES.glob('*.py')):
        if p.stem in NOT_SCENES or p.stem in STANDALONE:
            continue
        src = p.read_text()
        if 'kit.run(' not in src:
            continue
        doc = ast.get_docstring(ast.parse(src)) or ''
        out[p.stem] = doc.split('\n')[0]
    return out


def scene_catalog():
    return '\n'.join(f'- {k}: {v.split(":", 1)[-1].strip()}' for k, v in kit_scenes().items())


def example_source(name):
    name = (name or '').strip().replace('.py', '')
    if name not in kit_scenes():
        name = 'scene_template'
    return name, (SCENES / f'{name}.py').read_text()


@lru_cache()
def blueprints(path):
    """Blueprint ids available on the server (from a dump like agentic/data/blueprints_0.9.12.json); None = unknown."""
    import json
    from pathlib import Path
    if not path or not Path(path).exists():
        return None
    return frozenset(json.loads(Path(path).read_text())['ids'])


def prop_list(path):
    ids = blueprints(path)
    return ', '.join(sorted(i[len('static.prop.'):] for i in ids if i.startswith('static.prop.'))) if ids else ''


@lru_cache()
def template_source():
    return (SCENES / 'scene_template.py').read_text()


@lru_cache()
def module_names(mod):
    """Top-level names defined in scenes/<mod>.py (functions, classes, assignments, imports)."""
    tree = ast.parse((SCENES / f'{mod}.py').read_text())
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        names.add(x.id)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                names.add((a.asname or a.name).split('.')[0])
    return frozenset(names)


@lru_cache()
def class_members(mod, *classes):
    """Methods, class attributes and self.<x> assignments of the given classes in scenes/<mod>.py."""
    tree = ast.parse((SCENES / f'{mod}.py').read_text())
    names = set()
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name in classes:
            for b in n.body:
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(b.name)
                elif isinstance(b, ast.Assign):
                    names.update(t.id for t in b.targets if isinstance(t, ast.Name))
            for x in ast.walk(n):
                if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id == 'self' \
                        and isinstance(x.ctx, ast.Store):
                    names.add(x.attr)
    return frozenset(names)


# ── few-shot library (agentic/fewshot): verified material only; see agentic/fewshot/README.md ──

FEWSHOT = Path(__file__).resolve().parent / 'fewshot'


def _held(item_names, holdout):
    return any(h and h.lower() in {str(n).lower() for n in item_names if n} for h in holdout or ())


def snippets(text, holdout=(), max_topical=3):
    """Code patterns: every always-on one (keywords '*') plus up to max_topical whose keywords occur in `text`
    (the idea + spec) as whole words, most hits first."""
    always, topical, low = [], [], text.lower()
    for p in sorted((FEWSHOT / 'snippets').glob('*.md')):
        head, body = p.read_text().split('```python', 1)
        meta = dict(ln.split(':', 1) for ln in head.strip().splitlines() if ':' in ln)
        kws = [k.strip().lower() for k in meta.get('keywords', '').split(',') if k.strip()]
        if _held([p.stem, meta.get('task', '').strip()], holdout):
            continue
        item = (p.stem, meta.get('title', '').strip(), '```python' + body.strip())
        if kws == ['*']:
            always.append(item)
            continue
        hits = sum(1 for k in kws if re.search(r'\b' + re.escape(k) + r's?\b', low))
        if hits:
            topical.append((-hits, item))
    topical.sort(key=lambda x: x[0])
    return [it for _, it in topical[:max_topical]] + always


def idea_examples(holdout=()):
    import json
    ex = []
    for p in sorted((FEWSHOT / 'ideas').glob('*.json')):
        d = json.loads(p.read_text())
        if not _held([d.get('name'), p.stem, d.get('task')], holdout):
            d.pop('verified', None)
            d.pop('task', None)
            ex.append(d)
    return ex


def feedback_examples(holdout=()):
    import json
    p = FEWSHOT / 'feedback.json'
    if not p.exists():
        return []
    return [e for e in json.loads(p.read_text()) if not _held([e.get('task'), e.get('source')], holdout)]


def method_arity(mod, *classes):
    """{method: (min_args, max_args or None)} for the given classes in scenes/<mod>.py, self excluded; a method
    defined by several classes gets the widest range (any of them may be the runtime object)."""
    tree = ast.parse((SCENES / f'{mod}.py').read_text())
    out = {}
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name in classes:
            for b in n.body:
                if isinstance(b, ast.FunctionDef) and not b.name.startswith('__'):
                    pos = [a.arg for a in b.args.args][1:]
                    lo = len(pos) - len(b.args.defaults)
                    hi = None if b.args.vararg else len(pos) + len(b.args.kwonlyargs)
                    if b.name in out:
                        olo, ohi = out[b.name]
                        lo, hi = min(lo, olo), (None if hi is None or ohi is None else max(hi, ohi))
                    out[b.name] = (lo, hi)
    return out
