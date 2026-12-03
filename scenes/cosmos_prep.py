"""Turn a CARLA render made with --control-cams into Cosmos-Transfer2.5 inputs (2026-10-24).

Usage:
  python3 cosmos_prep.py RUN_DIR OUT_DIR --prompt "..." [--trim 20] [--frames N] [--start 0]
           [--controls edge,seg,depth,vis] [--weights edge=1.0,seg=1.0,depth=0.5,vis=0.3] [--guidance 3]

RUN_DIR: <out>/<scene>/<variant>_NNN of a render with `--view ego --control-cams` (ego/video.mp4,
ego_depth/frames/*.png, ego_seg/frames/*.png, labels.json). OUT_DIR gets, all at the render's fps and size:
  input.mp4  the ego RGB video (the first --trim frames dropped, like the dataset's trim_start)
  depth.mp4  inverse depth, near = bright (the convention of the depth model Cosmos was trained with),
             normalised over the whole clip (1st-99th percentile) so it does not flicker
  seg.mp4    CARLA semantic classes as flat colours (Cityscapes-style palette)
  edge.mp4   Canny edges of the RGB frames
  spec.json  the Cosmos inference spec (prompt, input video, controls, weights), plus prompt.txt
--start / --frames cut a sub-range (after the trim), e.g. a 93-frame test chunk.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

# CARLA 0.9.16 semantic tags -> colours (Cityscapes palette, as CARLA's CityScapesPalette converter)
PALETTE = {
    0: (0, 0, 0), 1: (128, 64, 128), 2: (244, 35, 232), 3: (70, 70, 70), 4: (102, 102, 156), 5: (190, 153, 153),
    6: (153, 153, 153), 7: (250, 170, 30), 8: (220, 220, 0), 9: (107, 142, 35), 10: (152, 251, 152),
    11: (70, 130, 180), 12: (220, 20, 60), 13: (255, 0, 0), 14: (0, 0, 142), 15: (0, 0, 70), 16: (0, 60, 100),
    17: (0, 80, 100), 18: (0, 0, 230), 19: (119, 11, 32), 20: (110, 190, 160), 21: (170, 120, 50),
    22: (55, 90, 80), 23: (45, 60, 150), 24: (157, 234, 50), 25: (81, 0, 81), 26: (150, 100, 100),
    27: (230, 150, 140), 28: (180, 165, 180),
}
LUT = np.zeros((256, 3), np.uint8)
for tag, rgb in PALETTE.items():
    LUT[tag] = rgb[::-1]                     # BGR for OpenCV


def read_rgb(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames


def depth_m(png):
    """CARLA raw depth (saved as B, G, R bytes) -> metres."""
    a = cv2.imread(str(png), cv2.IMREAD_UNCHANGED).astype(np.float64)
    return (a[:, :, 2] + a[:, :, 1] * 256.0 + a[:, :, 0] * 65536.0) / (256.0 ** 3 - 1) * 1000.0


def write_mp4(frames, path, fps):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                          '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                          '-crf', '12', str(path)], stdin=subprocess.PIPE)
    for f in frames:
        if f.ndim == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f'ffmpeg failed for {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--prompt', required=True)
    ap.add_argument('--trim', type=int, default=20, help='frames dropped at the start (dataset trim_start)')
    ap.add_argument('--start', type=int, default=0, help='first frame after the trim')
    ap.add_argument('--frames', type=int, default=0, help='number of frames (0 = to the end)')
    ap.add_argument('--controls', default='edge,seg,depth,vis')
    ap.add_argument('--weights', default='edge=1.0,seg=1.0,depth=0.5,vis=0.3')
    ap.add_argument('--guidance', type=float, default=3.0)
    ap.add_argument('--canny', default='100,200', help='Canny low,high thresholds')
    a = ap.parse_args()
    run, out = Path(a.run_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fps = json.loads((run / 'labels.json').read_text())['fps']

    rgb = read_rgb(run / 'ego' / 'video.mp4')
    depth_pngs = sorted((run / 'ego_depth' / 'frames').glob('*.png'))
    seg_pngs = sorted((run / 'ego_seg' / 'frames').glob('*.png'))
    if not (len(rgb) == len(depth_pngs) == len(seg_pngs)):
        raise SystemExit(f'frame counts differ: rgb {len(rgb)} depth {len(depth_pngs)} seg {len(seg_pngs)}')
    lo = a.trim + a.start
    hi = len(rgb) if a.frames <= 0 else min(len(rgb), lo + a.frames)
    rgb, depth_pngs, seg_pngs = rgb[lo:hi], depth_pngs[lo:hi], seg_pngs[lo:hi]
    controls = [c for c in a.controls.split(',') if c]
    weights = dict(kv.split('=') for kv in a.weights.split(','))

    write_mp4(rgb, out / 'input.mp4', fps)
    spec = {'name': out.name, 'prompt': a.prompt, 'video_path': str((out / 'input.mp4').resolve()),
            'guidance': a.guidance}
    if 'edge' in controls:
        t1, t2 = (int(x) for x in a.canny.split(','))
        write_mp4([cv2.Canny(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), t1, t2) for f in rgb], out / 'edge.mp4', fps)
        spec['edge'] = {'control_path': str((out / 'edge.mp4').resolve()), 'control_weight': float(weights['edge'])}
    if 'seg' in controls:
        segs = [LUT[cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[:, :, 2]] for p in seg_pngs]
        write_mp4(segs, out / 'seg.mp4', fps)
        spec['seg'] = {'control_path': str((out / 'seg.mp4').resolve()), 'control_weight': float(weights['seg'])}
    if 'depth' in controls:
        inv = [1.0 / np.maximum(depth_m(p), 0.5) for p in depth_pngs]          # disparity, near = large
        sample = np.concatenate([d[::8, ::8].ravel() for d in inv])
        p1, p99 = np.percentile(sample, 1), np.percentile(sample, 99)
        dep = [(np.clip((d - p1) / (p99 - p1), 0, 1) * 255).astype(np.uint8) for d in inv]
        write_mp4(dep, out / 'depth.mp4', fps)
        spec['depth'] = {'control_path': str((out / 'depth.mp4').resolve()),
                         'control_weight': float(weights['depth'])}
    if 'vis' in controls:
        spec['vis'] = {'control_weight': float(weights['vis'])}               # blur: computed by Cosmos
    (out / 'prompt.txt').write_text(a.prompt + '\n')
    (out / 'spec.json').write_text(json.dumps(spec, indent=2))
    print(f'{out}: {len(rgb)} frames {rgb[0].shape[1]}x{rgb[0].shape[0]} @ {fps} fps, controls {controls}')


if __name__ == '__main__':
    main()
