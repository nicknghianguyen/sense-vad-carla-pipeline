"""What the agents know about the toolkit, read live from the repo (docs + code) so it never drifts from kit.py.

- api_reference(): HOW_TO_CREATE_SCENES.md sections 4, 6, 7, 13 (concepts, Scene class, kit reference, pitfalls)
- scene_catalog(): one line per existing kit scene (docstring headline) - lets the creator pick a close example
- example_source(name): the code of an existing scene, used as the synthesizer's in-context example
"""
import ast
import re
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
