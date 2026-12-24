"""Static checks on a generated scene, before any render time is spent. Returns a list of problems (empty = ok).

Catches what a small code model gets wrong most often: hallucinated kit / scene_utils / site helpers, random draws
outside randomize() (breaks the anomaly/nominal twin), variant-dependent draws, missing methods, unsafe calls.
Every existing kit scene in scenes/ passes (tests/test_offline.py checks that)."""
import ast
import builtins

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


BP_PREFIXES = ('static.prop.', 'walker.pedestrian.', 'vehicle.')


def check(src, expect_name=None, blueprints=None, needs_street=False, carla_types=False, track_all=False):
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

    if blueprints:
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith(BP_PREFIXES) \
                    and '*' not in n.value and n.value not in blueprints:
                near = sorted(b for b in blueprints if b.startswith(n.value.rsplit('.', 1)[0] + '.'))
                hint = [b for b in near if n.value.rsplit('.', 1)[-1].replace('_', '')[:4] in b.replace('_', '')][:5]
                errs.append(f"line {n.lineno}: blueprint '{n.value}' does not exist on this server"
                            + (f"; did you mean {hint}?" if hint else ''))
        # iteration 5e: self.bike_id = 'bike_bicycle_01' ... .find(self.bike_id) (no prefix, so the rule above missed it)
        def key(e):
            return ('n', e.id) if isinstance(e, ast.Name) else ('a', e.attr) if isinstance(e, ast.Attribute) else None
        found, fed = [], set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'find' and n.args:
                a = n.args[0]
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    found.append(a)
                elif key(a):
                    fed.add(key(a))
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) \
                    and any(key(t) in fed for t in n.targets):
                found.append(n.value)
        for c in found:
            if not c.value.startswith(BP_PREFIXES) and '*' not in c.value and c.value not in blueprints:
                errs.append(f"line {c.lineno}: blueprint '{c.value}' does not exist on this server; blueprint ids look "
                            f"like 'vehicle.bh.crossbike' (kit.BIKES lists the bicycles)")

    # held-out set A (fighting, robbery_snatch): render crashes from carla type errors
    loc_makers = {'at', 'Location', 'get_location', 'offset'}
    def makes_location(e):
        return ((isinstance(e, ast.Call) and isinstance(e.func, (ast.Attribute, ast.Name))
                 and (e.func.attr if isinstance(e.func, ast.Attribute) else e.func.id) in loc_makers)
                or (isinstance(e, ast.Attribute) and e.attr == 'location'))
    loc_vars = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and makes_location(n.value)
                for t in n.targets if isinstance(t, ast.Name)} if carla_types else set()
    rot_vars = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, (ast.Attribute, ast.Name))
                and (n.value.func.attr if isinstance(n.value.func, ast.Attribute) else n.value.func.id) == 'Rotation'
                for t in n.targets if isinstance(t, ast.Name)} if carla_types else set()
    def is_rotation(e):
        return (isinstance(e, ast.Name) and e.id in rot_vars) or (
            isinstance(e, ast.Call) and isinstance(e.func, (ast.Attribute, ast.Name))
            and (e.func.attr if isinstance(e.func, ast.Attribute) else e.func.id) == 'Rotation')
    kit_yaw = kit_yaw_params() if carla_types else {}
    if carla_types:
        errs += site_number_subscripts(tree) + walker_control_on_vehicles(tree) + blueprint_subscripts(tree)
    for n in (ast.walk(tree) if carla_types else ()):          # set A v6 vandalism: kit.spawn_prop(..., Rotation)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                and n.func.attr in kit_yaw):
            pos = kit_yaw[n.func.attr]
            arg = n.args[pos] if len(n.args) > pos else next((k.value for k in n.keywords if k.arg == 'yaw'), None)
            if arg is not None and is_rotation(arg):
                errs.append(f'line {n.lineno}: kit.{n.func.attr}() takes yaw as a number of degrees (e.g. '
                            f'kit.yaw_of(s.axis)), not a carla.Rotation')
    for n in (ast.walk(tree) if carla_types else ()):          # cfg.codecheck_types
        if not isinstance(n, ast.Call) or not isinstance(n.func, (ast.Attribute, ast.Name)):
            continue
        fname = n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id
        if fname == 'set_transform' and n.args and makes_location(n.args[0]):
            errs.append(f'line {n.lineno}: set_transform() needs a carla.Transform(location, carla.Rotation(yaw=...)), '
                        f'not a Location')
        if fname == 'walk' and len(n.args) >= 2 and (makes_location(n.args[1]) or (     # set A riot_crowd
                isinstance(n.args[1], ast.Name) and n.args[1].id in loc_vars)):
            errs.append(f'line {n.lineno}: kit.walk(walker, direction, speed) needs a unit direction vector (e.g. '
                        f's.to_road_at(loc) or su.unit2d(a, b)), not a target Location')
        if fname == 'unit2d' and any(isinstance(x, ast.Call) and isinstance(x.func, (ast.Attribute, ast.Name)) and (
                x.func.attr if isinstance(x.func, ast.Attribute) else x.func.id) in (
                'cos', 'sin', 'tan', 'sqrt', 'float', 'abs', 'min', 'max', 'uniform', 'hypot', 'radians') for x in n.args):
            # set A v6 crowd_panic: su.unit2d(math.cos(a), math.sin(a)) crashed the first render
            errs.append(f'line {n.lineno}: su.unit2d(src, dst) takes two carla.Location objects, not numbers; for a '
                        f'direction from an angle use carla.Vector3D(math.cos(a), math.sin(a), 0)')
        if fname == 'Transform' and len(n.args) >= 2:
            r = n.args[1]
            if isinstance(r, (ast.Constant, ast.BinOp, ast.UnaryOp)) or (
                    isinstance(r, ast.Call) and isinstance(r.func, (ast.Attribute, ast.Name))
                    and (r.func.attr if isinstance(r.func, ast.Attribute) else r.func.id) in ('yaw_of', 'float', 'radians',
                                                                                                'degrees', 'atan2',
                    'Vector3D', 'Location', 'get_forward_vector', 'get_right_vector', 'axis_at', 'to_road_at', 'unit2d',
                    'get_location', 'at')) or (isinstance(r, ast.Attribute) and r.attr in ('axis', 'to_road', 'location')):
                errs.append(f'line {n.lineno}: carla.Transform(location, rotation) needs carla.Rotation(yaw=...) as its '
                            f'second argument, not a number, vector or location')

    if track_all:                                                  # cfg.track_all_actors (set A riot_crowd)
        errs += untracked_actors(tree)

    kit_alias = next((k for k, v in aliases.items() if v == 'kit'), None)
    su_alias = next((k for k, v in aliases.items() if v == 'scene_utils'), None)
    if not kit_alias:
        errs.append('missing "import kit"')

    # module-level helpers must exist
    kit_names, su_names = K.module_names('kit'), K.module_names('scene_utils')
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            chain = _attr_chain(n)
            if chain and chain[-2:] == ['BlueprintLibrary', 'Blueprint']:
                errs.append(f'line {n.lineno}: BlueprintLibrary.Blueprint does not exist; find(id) returns an ActorBlueprint')
            if (n.attr == 'rotation' and isinstance(n.value, ast.Call) and
                    isinstance(n.value.func, ast.Attribute) and n.value.func.attr in ('axis_at', 'to_road_at')):
                errs.append(f'line {n.lineno}: {n.value.func.attr}() returns Vector3D, not Transform; use carla.Rotation(yaw=kit.yaw_of(vector))')
        if (su_alias and isinstance(n, ast.Call) and _attr_chain(n.func) == [su_alias, 'unit2d']
                and any(isinstance(x, (ast.BinOp, ast.Constant, ast.UnaryOp)) or
                        (isinstance(x, ast.Attribute) and x.attr in ('x', 'y', 'z')) for x in n.args)):
            # iteration 3: su.unit2d(dx, dy) crashed three render attempts in a row ('float' has no attribute 'x')
            errs.append(f'line {n.lineno}: {su_alias}.unit2d(src, dst) takes two carla.Location objects and returns the '
                        f'unit vector from src to dst; it does not take dx, dy numbers')
        if (isinstance(n, ast.Call) and _attr_chain(n.func) in ([kit_alias, 'walk'], [su_alias, 'walk'])
                and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant)):
            errs.append(f'line {n.lineno}: walk(walker, direction, speed) needs a carla.Vector3D direction '
                        f'(e.g. s.to_road_at(loc)), not {n.args[1].value!r}')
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

    # iteration 4: ALLOW_STREET is a class attribute; a walker that must be in the road needs it (sidewalk guard)
    for x in ast.walk(tree):
        if isinstance(x, ast.Call) and any(k.arg == 'ALLOW_STREET' for k in x.keywords):
            errs.append(f'line {x.lineno}: ALLOW_STREET is not a function argument; set ALLOW_STREET = True in the '
                        f'class body')
    allow = any(isinstance(b, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ALLOW_STREET' for t in b.targets)
                and isinstance(b.value, ast.Constant) and b.value.value is True for b in cls.body)
    if needs_street and not allow:
        errs.append(f'class {cls.name} must set ALLOW_STREET = True: the checks need a pedestrian in the road, and '
                    f'without it kit\'s sidewalk guard stops every scripted walker at the edge of the road')

    # iteration 4: undefined local names in methods (NameError at render time), ctx aliases with unknown attributes
    module = set(dir(builtins))
    for b in tree.body:
        if isinstance(b, (ast.Import, ast.ImportFrom)):
            module |= {(a.asname or a.name.split('.')[0]) for a in b.names}
        elif isinstance(b, (ast.FunctionDef, ast.ClassDef)):
            module.add(b.name)
        elif isinstance(b, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            module |= {t.id for t in ast.walk(b) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
    for fn in methods.values():
        local = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        local |= {a.arg for a in (fn.args.vararg, fn.args.kwarg) if a}
        ctx_alias = set()
        for x in ast.walk(fn):
            if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del)):
                local.add(x.id)
            elif isinstance(x, (ast.FunctionDef, ast.Lambda)) and x is not fn:
                local |= {a.arg for a in x.args.args}
                if isinstance(x, ast.FunctionDef):
                    local.add(x.name)
            elif isinstance(x, ast.ExceptHandler) and x.name:
                local.add(x.name)
            elif isinstance(x, (ast.Global, ast.Nonlocal)):
                local |= set(x.names)
            if isinstance(x, ast.Assign):
                pairs = [(t, x.value) for t in x.targets]
                pairs += [(a, b) for t in x.targets if isinstance(t, ast.Tuple) and isinstance(x.value, ast.Tuple)
                          and len(t.elts) == len(x.value.elts) for a, b in zip(t.elts, x.value.elts)]
                ctx_alias |= {t.id for t, v in pairs if isinstance(t, ast.Name) and isinstance(v, ast.Attribute)
                              and _attr_chain(v) == ['self', 'ctx']}
        flagged = set()
        for x in ast.walk(fn):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id not in local | module | flagged:
                flagged.add(x.id)
                errs.append(f'line {x.lineno}: name {x.id!r} is not defined in {fn.name}() (NameError); a value from '
                            f'another method must be stored on self')
            if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id in ctx_alias \
                    and x.attr not in CTX_ATTRS:
                errs.append(f'line {x.lineno}: {x.value.id}.{x.attr} does not exist ({x.value.id} is self.ctx, which '
                            f'has {sorted(CTX_ATTRS)})')

    # iteration 5b: site helpers called with the wrong number of arguments (s.along(a, d) -> TypeError at render)
    arity = K.method_arity('kit', 'SidewalkSite', 'MirroredSite', 'ShiftedSite')
    for fn in methods.values():
        site_alias = set()
        for x in ast.walk(fn):
            if isinstance(x, ast.Assign):
                pairs = [(t, x.value) for t in x.targets]
                pairs += [(a, b) for t in x.targets if isinstance(t, ast.Tuple) and isinstance(x.value, ast.Tuple)
                          and len(t.elts) == len(x.value.elts) for a, b in zip(t.elts, x.value.elts)]
                site_alias |= {t.id for t, v in pairs if isinstance(t, ast.Name) and isinstance(v, ast.Attribute)
                               and _attr_chain(v) == ['self', 'site']}
        for x in ast.walk(fn):
            if not (isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr in arity):
                continue
            owner = _attr_chain(x.func.value)
            if owner != ['self', 'site'] and not (owner and len(owner) == 1 and owner[0] in site_alias):
                continue
            if any(isinstance(a, ast.Starred) for a in x.args) or any(k.arg is None for k in x.keywords):
                continue
            n, (lo, hi) = len(x.args) + len(x.keywords), arity[x.func.attr]
            if n < lo or (hi is not None and n > hi):
                want = f'{lo}' if lo == hi else f'{lo}-{hi}' if hi is not None else f'>= {lo}'
                errs.append(f'line {x.lineno}: site.{x.func.attr}() takes {want} argument(s), got {n}'
                            + (' (it takes one carla.Location; a position is s.at(a, d))'
                               if x.func.attr in ('along', 'kerb_dist', 'to_road_at') else ''))

    # entry point
    has_main =any(isinstance(n, ast.If) and 'kit.run' in ast.unparse(n) and '__main__' in ast.unparse(n)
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


SPAWNERS = {'spawn_walker', 'spawn_prop', 'try_spawn_actor', 'spawn_actor', 'spawn_car', 'spawn_vehicle'}


def _is_spawn(e):
    return (isinstance(e, ast.Call) and isinstance(e.func, (ast.Attribute, ast.Name))
            and (e.func.attr if isinstance(e.func, ast.Attribute) else e.func.id) in SPAWNERS)


def _self_attr(e):
    return e.attr if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == 'self' else None


def untracked_actors(tree):
    """In every kit.Scene subclass, each actor spawned into self.<name> (directly, or appended to a self.<list>,
    also through a local variable) must be in self.tracked, and a list must be tracked whole, not one element:
    unscored actors cannot be measured or checked (held-out set A riot_crowd tracked 1 of 4 protesters)."""
    import re
    errs = []
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef) or not any(
                (b.attr if isinstance(b, ast.Attribute) else getattr(b, 'id', '')) == 'Scene' for b in cls.bases):
            continue
        spawned, single, tracked_src, tracked_nodes = {}, set(), [], []
        for fn in ast.walk(cls):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            local_spawn = {t.id for n in ast.walk(fn) if isinstance(n, ast.Assign) and _is_spawn(n.value)
                           for t in n.targets if isinstance(t, ast.Name)}
            for n in ast.walk(fn):
                if isinstance(n, ast.Assign) and _is_spawn(n.value):
                    for t in n.targets:
                        if _self_attr(t):
                            spawned.setdefault(_self_attr(t), n.lineno)
                            single.add(_self_attr(t))
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'append'
                        and n.args and _self_attr(n.func.value)
                        and (_is_spawn(n.args[0]) or (isinstance(n.args[0], ast.Name) and n.args[0].id in local_spawn))):
                    spawned.setdefault(_self_attr(n.func.value), n.lineno)
                if isinstance(n, (ast.Assign, ast.AugAssign)):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    if any((isinstance(t, ast.Attribute) and t.attr == 'tracked') or (
                            isinstance(t, ast.Subscript) and isinstance(t.value, ast.Attribute)
                            and t.value.attr == 'tracked') for t in targets):
                        tracked_src.append(ast.unparse(n.value))
                        tracked_nodes.append(n.value)
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ('append', 'extend')
                        and isinstance(n.func.value, ast.Attribute) and n.func.value.attr == 'tracked'):
                    tracked_src.append(' '.join(ast.unparse(a) for a in n.args))
                    tracked_nodes.extend(n.args)
        text = ' '.join(tracked_src)
        # self.<list>[i] inside a comprehension or loop expression tracks the whole list (v6 riot_crowd:
        # [(f'protester_{i+1}', self.protesters[i]) for i in range(4)] was wrongly read as one element)
        in_comp, indices = set(), {}
        for node in tracked_nodes:
            for sub in ast.walk(node):                  # self.<list>[0], [1], [2]: several elements named explicitly
                if isinstance(sub, ast.Subscript) and _self_attr(sub.value) and isinstance(sub.slice, ast.Constant):
                    indices.setdefault(_self_attr(sub.value), set()).add(sub.slice.value)
        in_comp |= {k for k, v in indices.items() if len(v) >= 2}    # set A v7 crowd_panic: [0],[1],[2] listed
        for node in tracked_nodes:
            for comp in ast.walk(node):
                if isinstance(comp, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
                    for sub in ast.walk(comp):
                        if isinstance(sub, ast.Subscript) and _self_attr(sub.value):
                            in_comp.add(_self_attr(sub.value))
        for name, ln in sorted(spawned.items(), key=lambda kv: kv[1]):
            whole = name in in_comp or re.search(r'\bself\.' + name + r'\b(?!\s*\[)', text)
            if not whole:
                part = re.search(r'\bself\.' + name + r'\s*\[', text) and name not in single
                errs.append(f"line {ln}: " + (f"only some of self.{name} are in self.tracked; track all of them, e.g. "
                                              f"[(f'role_{{k}}', a) for k, a in enumerate(self.{name})]" if part else
                                              f"self.{name} is spawned but never added to self.tracked; track every "
                                              f"scripted actor, e.g. self.tracked = [('role', self.{name})]"))
    return errs


_KIT_YAW = None


def kit_yaw_params():
    """{kit function: index of its 'yaw' parameter}, read from scenes/kit.py (module-level functions only)."""
    global _KIT_YAW
    if _KIT_YAW is None:
        from .config import REPO
        _KIT_YAW = {}
        try:
            mod = ast.parse((REPO / 'scenes' / 'kit.py').read_text())
        except OSError:
            return _KIT_YAW
        for f in mod.body:
            if isinstance(f, ast.FunctionDef):
                names = [a.arg for a in f.args.args]
                if 'yaw' in names:
                    _KIT_YAW[f.name] = names.index('yaw')
    return _KIT_YAW


SITE_NUMBERS = {'s_mid', 'road_len', 'walk_w', 'sw_width', 'road_width'}


def site_number_subscripts(tree):
    """site.s_mid[0] etc.: these site attributes are numbers (set A v7 sidewalk_cyclist crashed twice)."""
    errs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and n.value.attr in SITE_NUMBERS:
            errs.append(f'line {n.lineno}: site.{n.value.attr} is a number (metres), not a list; do not index it')
    return errs


def walker_control_on_vehicles(tree):
    """self.go(self.bike, ...) / kit.walk(self.bike, ...) on an actor spawned with try_spawn_actor / spawn_actor (a
    vehicle, bicycles included): CARLA raises Vehicle.apply_control(WalkerControl) (set A v7 sidewalk_cyclist)."""
    vehicles = set()
    for n in ast.walk(tree):
        if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                and n.value.func.attr in ('try_spawn_actor', 'spawn_actor')):
            vehicles |= {_self_attr(t) for t in n.targets if _self_attr(t)}
    errs = []
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'Idler'
                and len(n.args) > 1 and _self_attr(n.args[1]) in vehicles):
            errs.append(f'line {n.lineno}: kit.Idler is for walkers; self.{_self_attr(n.args[1])} is a vehicle (bicycles '
                        f'too): hold it with kit.Rider(...).drive(d, brake=True) before the trigger')
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ('go', 'walk', 'stand')
                and n.args and _self_attr(n.args[0]) in vehicles):
            errs.append(f'line {n.lineno}: {n.func.attr}() is for walkers; self.{_self_attr(n.args[0])} is a vehicle '
                        f'(bicycles too): drive it with kit.Rider(ctx, bike, kmh).drive(d) or set_transform')
    return errs


def blueprint_subscripts(tree):
    """library.find(id)[0] / bp = library.find(id) ... bp[0]: find() returns ONE ActorBlueprint, not a list
    (set A v7 car_on_sidewalk). filter() returns a list."""
    found = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
             and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'find'
             for t in n.targets if isinstance(t, ast.Name)}
    errs = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Subscript):
            continue
        v = n.value
        if ((isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == 'find')
                or (isinstance(v, ast.Name) and v.id in found)):
            errs.append(f'line {n.lineno}: blueprint_library().find(id) returns one ActorBlueprint; do not index it '
                        f'(filter() returns a list)')
    return errs
