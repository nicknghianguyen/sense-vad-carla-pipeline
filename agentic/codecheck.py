"""Static checks on a generated scene, before any render time is spent. Returns a list of problems (empty = ok).

Catches what a small code model gets wrong most often: hallucinated kit / scene_utils / site helpers, random draws
outside randomize() (breaks the anomaly/nominal twin), variant-dependent draws, missing methods, unsafe calls.
Every existing kit scene in scenes/ passes (tests/test_offline.py checks that)."""
import ast

from . import knowledge as K

ALLOWED_IMPORTS = {'carla', 'kit', 'scene_utils', 'math'}
FORBIDDEN_CALLS = {'open', 'exec', 'eval', 'compile', '__import__', 'input', 'breakpoint', 'exit', 'quit'}
FORBIDDEN_MODULES = {'os', 'sys', 'subprocess', 'socket', 'shutil', 'pathlib', 'time', 'random', 'importlib',
                     'urllib', 'requests', 'threading', 'multiprocessing'}
REQUIRED = ('randomize', 'setup', 'update', 'key')
CTX_ATTRS = {'args', 'client', 'world', 'cmap', 'rng', 'site', 'real_site', 'fps', 'weather_p', 'sess', 'ticks'}
SCENE_RUNTIME_ATTRS = {'ego', 'ctx', 'rng', 'site', 'anomaly', 'ev_start', 'ev_end', 'tracked', 'kerb'}


def _attr_chain(node):
    """a.b.c -> ['a', 'b', 'c'] (None if the root is not a Name)."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return parts[::-1]
    return None


def check(src, expect_name=None):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f'SyntaxError line {e.lineno}: {e.msg}']
    errs = []
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                root = a.name.split('.')[0]
                if root not in ALLOWED_IMPORTS:
                    errs.append(f'line {n.lineno}: import {a.name} is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})')
                aliases[a.asname or root] = root
        elif isinstance(n, ast.ImportFrom):
            errs.append(f'line {n.lineno}: "from {n.module} import ..." is not allowed; use "import kit", '
                        f'"import scene_utils as su", "import carla", "import math"')
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FORBIDDEN_CALLS:
            errs.append(f'line {n.lineno}: call to {n.func.id}() is not allowed')
        elif isinstance(n, ast.Name) and n.id in FORBIDDEN_MODULES and n.id not in aliases:
            errs.append(f'line {n.lineno}: module {n.id} is not available in a scene')
        elif isinstance(n, ast.Attribute) and n.attr.startswith('__') and n.attr not in ('__init__',):
            errs.append(f'line {n.lineno}: dunder attribute access ({n.attr}) is not allowed')

    kit_alias = next((k for k, v in aliases.items() if v == 'kit'), None)
    su_alias = next((k for k, v in aliases.items() if v == 'scene_utils'), None)
    if not kit_alias:
        errs.append('missing "import kit"')

    # module-level helpers must exist
    kit_names, su_names = K.module_names('kit'), K.module_names('scene_utils')
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            if n.value.id == kit_alias and n.attr not in kit_names:
                errs.append(f'line {n.lineno}: kit.{n.attr} does not exist')
            elif su_alias and n.value.id == su_alias and n.attr not in su_names:
                errs.append(f'line {n.lineno}: {su_alias}.{n.attr} does not exist in scene_utils')

    # the scene class
    classes = [c for c in tree.body if isinstance(c, ast.ClassDef)
               and any(_attr_chain(b) == [kit_alias, 'Scene'] for b in c.bases)]
    if len(classes) != 1:
        errs.append(f'expected exactly one class subclassing kit.Scene, found {len(classes)}')
        return errs
    cls = classes[0]
    methods = {b.name: b for b in cls.body if isinstance(b, ast.FunctionDef)}
    for m in REQUIRED:
        if m not in methods:
            errs.append(f'class {cls.name} must define {m}()')
    if 'update' in methods and len(methods['update'].args.args) != 3:
        errs.append('update must be defined as update(self, i, t)')
    if 'key' in methods and methods['key'].args.args and len(methods['key'].args.args) != 1:
        errs.append('key must be defined as key(self)')

    name_val = scene_name(src)
    if not name_val:
        errs.append(f'class {cls.name} must set NAME = CATEGORY = \'<label>\'')
    elif expect_name and name_val != expect_name:
        errs.append(f'NAME is {name_val!r}, expected {expect_name!r}')

    # randomness only in randomize(); no variant branching there
    for mname, fn in methods.items():
        for x in ast.walk(fn):
            ch = _attr_chain(x) if isinstance(x, ast.Attribute) else None
            if not ch:
                continue
            if ch[:2] == ['self', 'rng'] and mname != 'randomize':
                errs.append(f'line {x.lineno}: self.rng used in {mname}(); draw every random value in randomize() '
                            f'(other methods must reuse the drawn values, or use kit.Idler/Fidget with a seed)')
            if ch[:2] == ['self', 'anomaly'] and mname == 'randomize':
                errs.append(f'line {x.lineno}: randomize() must not depend on self.anomaly (both variants draw the same)')
            if ch[:3] == ['self', 'ctx', 'rng'] and mname != 'randomize':
                errs.append(f'line {x.lineno}: ctx.rng used outside randomize()')
            if len(ch) >= 3 and ch[:2] == ['self', 'ctx'] and ch[2] not in CTX_ATTRS:
                errs.append(f'line {x.lineno}: self.ctx.{ch[2]} does not exist (ctx has {sorted(CTX_ATTRS)})')

    # self.<x> must be defined somewhere (this class, kit.Scene, or the runner)
    own = {b.name for b in cls.body if isinstance(b, ast.FunctionDef)}
    own |= {x.id for b in cls.body if isinstance(b, ast.Assign) for t in b.targets for x in ast.walk(t)
            if isinstance(x, ast.Name)}
    for x in ast.walk(cls):
        if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id == 'self' \
                and isinstance(x.ctx, ast.Store):
            own.add(x.attr)
    base = K.class_members('kit', 'Scene') | SCENE_RUNTIME_ATTRS
    seen = set()
    for x in ast.walk(cls):
        if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id == 'self' \
                and isinstance(x.ctx, ast.Load) and x.attr not in own and x.attr not in base and x.attr not in seen:
            seen.add(x.attr)
            errs.append(f'line {x.lineno}: self.{x.attr} is used but never set')

    # site helpers
    site_names = K.class_members('kit', 'SidewalkSite', 'MirroredSite', 'ShiftedSite')
    for x in ast.walk(cls):
        if isinstance(x, ast.Attribute):
            ch = _attr_chain(x)
            if ch and ch[:2] == ['self', 'site'] and len(ch) == 3 and ch[2] not in site_names:
                errs.append(f'line {x.lineno}: self.site.{ch[2]} does not exist')

    # entry point
    has_main = any(isinstance(n, ast.If) and 'kit.run' in ast.unparse(n) and '__main__' in ast.unparse(n)
                   for n in tree.body)
    if not has_main:
        errs.append(f"missing entry point: if __name__ == '__main__': kit.run({cls.name})")
    return sorted(set(errs), key=lambda e: (not e.startswith('line'), e))


def scene_name(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for c in tree.body:
        if isinstance(c, ast.ClassDef):
            for b in c.body:
                if isinstance(b, ast.Assign) and isinstance(b.value, ast.Constant) \
                        and any(isinstance(t, ast.Name) and t.id == 'NAME' for t in b.targets):
                    return b.value.value
    return None
