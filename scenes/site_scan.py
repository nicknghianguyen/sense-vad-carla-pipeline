"""Find candidate street sites for new scenes in a town (offline: reads the town's OpenDRIVE file, no server).

A kit site (kit.SIDEWALK_SITES) is one driving lane of one road with a sidewalk on its right, long enough for the
event (>= ~45 m; Town02 road 7 is 48 m), not too curved, ideally with a sidewalk across the road as well.

Usage:
  python3 site_scan.py Town04                 # ranked candidates
  python3 site_scan.py Town04 --min-len 80 --top 20
One row per road (lane -1, the kit convention: the ego drives toward increasing s; SidewalkSite steps right
to the kerb lane on multi-lane roads). 'lanes' = driving lanes in the ego's direction.
Prints a ready-to-paste SIDEWALK_SITES row per candidate. Then:
  1. add the row to SIDEWALK_SITES in kit.py (do NOT add it to SITE_ORDER: that list drives the seed -> site
     rule of the released dataset);
  2. render a quick look: python3 bag_theft.py --site <name> --preview --out /tmp/look  and inspect the stills;
  3. measure the clear walkway (cafe tables, planters, poles): set walk_w = (right, left) depth from the kerb in m
     that is free of clutter; left_ok=True only if the far sidewalk is visible from the ego lane;
  4. render a full test (anomaly + nominal) and run stuck_check.py / cctv_check.py / view_check.py.
Maps whose .xodr exists but whose map is not installed (Town06/07 without CARLA's AdditionalMaps) cannot be used.
"""
import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import carla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_utils as su  # noqa: E402


def right_sidewalk(wp):
    """The sidewalk lane to the right of the rightmost driving lane next to wp (None if there is none)."""
    r = wp.get_right_lane()
    while r is not None and r.lane_type in (carla.LaneType.Driving, carla.LaneType.Parking,
                                            carla.LaneType.Shoulder, carla.LaneType.Border, carla.LaneType.Biking):
        if r.lane_type == carla.LaneType.Driving and r.lane_id * wp.lane_id < 0:
            return None
        r = r.get_right_lane()
    return r if r is not None and r.lane_type == carla.LaneType.Sidewalk else None


def left_sidewalk(wp):
    """The sidewalk on the far side of the road (across the oncoming lanes)."""
    l, seen_opp = wp.get_left_lane(), False
    for _ in range(12):
        if l is None:
            return None
        if l.lane_type == carla.LaneType.Sidewalk and seen_opp:
            return l
        if l.lane_id * wp.lane_id < 0:
            seen_opp = True
        l = l.get_left_lane() if l.lane_id * wp.lane_id > 0 else l.get_right_lane()
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('town', help='e.g. Town04 (the OpenDRIVE file name without .xodr)')
    ap.add_argument('--min-len', type=float, default=45.0)
    ap.add_argument('--max-turn', type=float, default=90.0, help='max heading change over any 40 m (deg); curved roads rank lower but can work (Town05 road 24: 89, Town10HD road 5: 50)')
    ap.add_argument('--top', type=int, default=15)
    a = ap.parse_args()
    xodr = su.carla_root() / 'CarlaUE4/Content/Carla/Maps/OpenDrive' / f'{a.town}.xodr'
    if not xodr.exists():
        sys.exit(f'{xodr} not found (set CARLA_ROOT)')
    cmap = carla.Map(a.town, xodr.read_text())
    lanes = defaultdict(list)
    for wp in cmap.generate_waypoints(1.0):
        if wp.lane_type == carla.LaneType.Driving and not wp.is_junction:
            lanes[(wp.road_id, wp.lane_id)].append(wp)
    cands = []
    for (road, lane), wps in lanes.items():
        if lane != -1:
            continue                 # kit sites name lane -1 and step right to the kerb lane themselves
        wps.sort(key=lambda w: w.s)
        length = wps[-1].s - wps[0].s
        if length < a.min_len:
            continue
        sw = [right_sidewalk(w) for w in wps]
        cover = sum(s is not None for s in sw) / len(wps)
        if cover < 0.9:
            continue
        left = [left_sidewalk(w) for w in wps]
        left_cover = sum(s is not None for s in left) / len(wps)
        width = sum(s.lane_width for s in sw if s) / max(1, sum(s is not None for s in sw))
        lwidth = sum(s.lane_width for s in left if s) / max(1, sum(s is not None for s in left))
        # curvature where the event plays out: the largest heading change over any 40 m stretch
        yaws = [w.transform.rotation.yaw for w in wps]
        win = min(len(yaws) - 1, 40)
        turn = max(abs((yaws[k + win] - yaws[k] + 180) % 360 - 180) for k in range(len(yaws) - win))
        lanes_dir = 1
        r = wps[len(wps) // 2].get_right_lane()
        while r is not None and r.lane_type == carla.LaneType.Driving and r.lane_id * lane > 0:
            lanes_dir, r = lanes_dir + 1, r.get_right_lane()
        if turn > a.max_turn:
            continue
        score = length * cover * (1 + 0.5 * left_cover) / (1 + turn / 20.0)
        cands.append((score, road, lane, length, cover, left_cover, width, lwidth, turn, lanes_dir))
    cands.sort(reverse=True)
    print(f'{a.town}: {len(cands)} candidate lanes (len >= {a.min_len} m, sidewalk >= 90 %, turn <= {a.max_turn} deg)')
    print(f'{"road":>5} {"lanes":>5} {"len m":>6} {"sw %":>5} {"far %":>5} {"sw w":>5} {"far w":>5} {"turn40":>6}')
    for _, road, lane, length, cover, lc, w, lw, turn, nl in cands[:a.top]:
        print(f'{road:5d} {nl:5d} {length:6.0f} {100 * cover:5.0f} {100 * lc:5.0f} {w:5.1f} {lw:5.1f} {turn:6.0f}')
    print('\nSIDEWALK_SITES rows (walk_w = sidewalk width until measured; left_ok needs a visual check):')
    for _, road, lane, length, cover, lc, w, lw, turn, nl in cands[:a.top]:
        name = f'{a.town.lower()}_road{road}'
        print(f"    '{name}': dict(town='{a.town}', road={road}, lane={lane}, left_ok={lc > 0.9}, "
              f"walk_w=({w:.1f}, {lw:.1f})),")


if __name__ == '__main__':
    main()
