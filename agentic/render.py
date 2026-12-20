"""Run a generated scene in CARLA (one variant, one seed), trim the spawn-settle frames, and classify failures.

A failed render is either the scene's fault (an exception in its code -> back to the synthesizer with the
traceback) or the infrastructure's (server down / RPC time-out / GPU lost -> retry, never blamed on the agent).
Renders are sequential: one CARLA server = one render at a time."""
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import SCENES

INFRA_PATTERNS = ("can't open file", 'No module named', 'time-out', 'timeout', 'waiting for the simulator', 'VK_ERROR_DEVICE_LOST', 'Connection refused',
                  'rpc::rpc_error', 'Segmentation fault', 'core dumped')


@dataclass
class RenderResult:
    ok: bool
    clip_dir: Path = None
    kind: str = ''              # '' | 'code' | 'infra' | 'no_output'
    error: str = ''             # traceback tail / message, for the synthesizer
    log_path: Path = None
    seconds: float = 0.0
    cmd: list = field(default_factory=list)


def traceback_tail(log, max_lines=30):
    i = log.rfind('Traceback (most recent call last)')
    tail = log[i:] if i != -1 else log
    lines = [ln for ln in tail.strip().splitlines() if ln.strip()]
    return '\n'.join(lines[-max_lines:])


def classify(returncode, log):
    if returncode == 0:
        return ''
    if 'Traceback' in log:
        last = traceback_tail(log, 3)
        if any(p.lower() in last.lower() for p in INFRA_PATTERNS) or 'RuntimeError: time-out' in last:
            return 'infra'
        return 'code'
    if any(p.lower() in log.lower() for p in INFRA_PATTERNS) or returncode < 0:
        return 'infra'
    return 'code'


def render(cfg, script, seed, variant, view, out_root, extra_args=(), log_dir=None):
    script, out_root = Path(script).resolve(), Path(out_root).resolve()   # the scene runs with cwd=scenes/
    cmd = [cfg.carla_python, str(script), '--seed', str(seed), '--variant', variant, '--view', view,
           '--frames', 'none', '--no-display', '--out', str(out_root), '--host', cfg.host, '--port', str(cfg.port),
           '--tm-port', str(cfg.tm_port)] + list(cfg.extra_render_args) + list(extra_args)
    env = dict(os.environ, PYTHONPATH=str(SCENES) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    if cfg.carla_root:
        env['CARLA_ROOT'] = cfg.carla_root
    log_path = Path(log_dir or out_root) / f'render_{variant}_{seed:03d}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=str(SCENES), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=cfg.render_timeout_s)
        rc, log = p.returncode, p.stdout + '\n' + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, log = -9, f'render timed out after {cfg.render_timeout_s} s\n{e.stdout or ""}{e.stderr or ""}'
    log_path.write_text(' '.join(cmd) + '\n\n' + log)
    res = RenderResult(ok=False, log_path=log_path, seconds=round(time.time() - t0, 1), cmd=cmd)
    kind = classify(rc, log)
    if kind:
        res.kind = kind
        res.error = traceback_tail(log) if kind == 'code' else log.strip().splitlines()[-1:][0] if log.strip() else ''
        if rc == -9:
            res.kind, res.error = 'code', ('render did not finish within the time limit: the scene probably never '
                                           'reaches its end (an endless wait / phase that never advances)')
        return res
    m = re.search(r'labels -> (\S+labels\.json)', log)
    clip = Path(m.group(1)).parent if m else out_root / _name_from(script) / f'{variant}_{seed:03d}'
    if not (clip / 'labels.json').exists():
        res.kind, res.error = 'no_output', 'the render exited without writing labels.json'
        return res
    res.ok, res.clip_dir = True, clip
    return res


def status_lines(log_path, n=12):
    """The scene's own progress lines (kit.run prints update()'s status string every 256 frames)."""
    try:
        lines = Path(log_path).read_text().splitlines()
    except (OSError, TypeError):
        return []
    return [ln.strip() for ln in lines if re.match(r'\s*frame \d+/\d+', ln)][-n:]


def _name_from(script):
    from .codecheck import scene_name
    return scene_name(Path(script).read_text()) or Path(script).stem


def trim(cfg, out_root, frames=None):
    """trim_start.py on a finished output root (never while a render writes into it)."""
    n = cfg.trim_frames if frames is None else frames
    if n <= 0:
        return True
    p = subprocess.run([cfg.carla_python, str(SCENES / 'trim_start.py'), str(out_root), '--frames', str(n),
                        '--jobs', '2'], cwd=str(SCENES), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return p.returncode == 0 and 'problems=0' in p.stdout


def probe(cfg, clip):
    """road_probe.py on a finished, trimmed clip (needs the server with the same map loaded: right after render)."""
    p = subprocess.run([cfg.carla_python, str(Path(__file__).with_name('road_probe.py')), str(clip), '--host', cfg.host,
                        '--port', str(cfg.port)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return p.returncode == 0


def stuck_report(cfg, out_root):
    p = subprocess.run([cfg.carla_python, str(SCENES / 'stuck_check.py'), str(out_root)], cwd=str(SCENES),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return (p.stdout + p.stderr).strip()


def server_alive(cfg):
    """Quick reachability probe of the CARLA RPC port."""
    import socket
    try:
        with socket.create_connection((cfg.host, cfg.port), timeout=3):
            return True
    except OSError:
        return False
