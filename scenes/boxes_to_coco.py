"""Convert a clip's boxes.json (render with --boxes) into a COCO detection file for one camera.

Usage:
  python3 boxes_to_coco.py RUN_DIR [--camera ego] [--roles thief,victim] [--anomaly-only] [--min-visible 50]
                           [--out RUN_DIR/coco_ego.json] [--draw 5]
RUN_DIR = <label>/<variant>_NNN with labels.json + boxes.json.
- images: one per video frame (file_name '<camera>/frames/NNNNNN.jpg'; extract them with
  ffmpeg -i <camera>/video.mp4 -start_number 0 <camera>/frames/%06d.jpg if you need the files);
- categories: pedestrian, vehicle, bicycle, motorcycle, prop;
- each annotation carries actor_id, role (scene role names for kit scenes, e.g. thief; 'ego' for the ego car),
  visible_px (pixels of the actor in the instance-segmentation image) and anomaly (frame label 0/1).
--roles keeps only those roles (e.g. the people involved in the anomaly); --anomaly-only keeps only frames
labelled 1; --min-visible drops boxes with fewer visible pixels. --draw N saves N frames with the boxes drawn
(to RUN_DIR/boxes_preview/) so you can check them by eye.
"""
import argparse
import json
from pathlib import Path

BIKES = ('crossbike', 'century', 'omafiets')
MOTOS = ('harley', 'ninja', 'yzf', 'vespa', 'low_rider', 'zx125')
CATS = ['pedestrian', 'vehicle', 'bicycle', 'motorcycle', 'prop']


def category(type_id):
    if type_id.startswith('walker.'):
        return 'pedestrian'
    if type_id.startswith('static.'):
        return 'prop'
    if any(b in type_id for b in BIKES):
        return 'bicycle'
    if any(m in type_id for m in MOTOS):
        return 'motorcycle'
    return 'vehicle'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run', help='clip folder with boxes.json and labels.json (trim it first with trim_start.py)')
    ap.add_argument('--camera', default='ego', help='camera name in boxes.json: ego, cctv or a rig camera')
    ap.add_argument('--roles', default='', help='comma-separated tracked roles to keep (see view_check.py --list); default all actors')
    ap.add_argument('--anomaly-only', action='store_true', help='only frames inside the anomaly interval')
    ap.add_argument('--min-visible', type=int, default=1, help='drop boxes with fewer visible pixels (instance-seg check)')
    ap.add_argument('--out', default=None, help='output json (default RUN/coco_<camera>.json)')
    ap.add_argument('--draw', type=int, default=0, help='save N frames with boxes drawn to RUN/boxes_preview/')
    a = ap.parse_args()
    run = Path(a.run)
    lab = json.loads((run / 'labels.json').read_text())
    bx = json.loads((run / 'boxes.json').read_text())
    if a.camera not in bx['cameras']:
        raise SystemExit(f'camera {a.camera!r} not in boxes.json: {list(bx["cameras"])}')
    W, H = lab['cameras'][a.camera]['width'], lab['cameras'][a.camera]['height']
    roles = {r.strip() for r in a.roles.split(',') if r.strip()}
    flags = lab['frame_labels']
    images, anns = [], []
    for i, rows in enumerate(bx['cameras'][a.camera]):
        if a.anomaly_only and not flags[i]:
            continue
        images.append({'id': i, 'file_name': f'{a.camera}/frames/{i:06d}.jpg', 'width': W, 'height': H, 'frame': i})
        for aid, x1, y1, x2, y2, vis in rows:
            info = bx['actors'].get(str(aid), {'type': '?', 'role': ''})
            if roles and info['role'] not in roles:
                continue
            if vis is not None and vis < a.min_visible:
                continue
            anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': CATS.index(category(info['type'])) + 1,
                         'bbox': [x1, y1, round(x2 - x1, 1), round(y2 - y1, 1)], 'area': round((x2 - x1) * (y2 - y1), 1),
                         'iscrowd': 0, 'actor_id': aid, 'role': info['role'], 'type_id': info['type'],
                         'visible_px': vis, 'anomaly': flags[i]})
    doc = {'info': {'description': f'{lab["scene"]} {lab["variant"]} seed {lab["seed"]} camera {a.camera}'},
           'images': images, 'annotations': anns,
           'categories': [{'id': k + 1, 'name': c} for k, c in enumerate(CATS)]}
    out = Path(a.out) if a.out else run / f'coco_{a.camera}.json'
    out.write_text(json.dumps(doc))
    print(f'{len(images)} images, {len(anns)} boxes -> {out}')
    if a.draw:
        import cv2
        cap = cv2.VideoCapture(str(run / a.camera / 'video.mp4'))
        (run / 'boxes_preview').mkdir(exist_ok=True)
        with_boxes = sorted({x['image_id'] for x in anns})
        pick = [with_boxes[int(k * (len(with_boxes) - 1) / max(1, a.draw - 1))] for k in range(min(a.draw, len(with_boxes)))]
        for i in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            if not ok:
                continue
            for x in anns:
                if x['image_id'] == i:
                    bx_, by, bw, bh = map(int, x['bbox'])
                    cv2.rectangle(img, (bx_, by), (bx_ + bw, by + bh), (0, 255, 0), 2)
                    cv2.putText(img, x['role'] or x['type_id'].split('.')[-1], (bx_, max(12, by - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(str(run / 'boxes_preview' / f'{a.camera}_{i:06d}.jpg'), img)
        print(f'drew {len(pick)} frames -> {run / "boxes_preview"}')


if __name__ == '__main__':
    main()
