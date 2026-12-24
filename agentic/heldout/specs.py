"""Held-out anomaly specs (written 2026-12-21, before any held-out run) and their hidden scoring contracts.

Each case: dataset class it is drawn from, the request both methods receive (title, anomaly rules, nominal rule), whether
allow_street is set, whether this repo's scene library already has a close analog (retrieval is part of both methods;
results are reported with and without these cases), and the hidden contract.

Hidden contract = variables bound to actor kinds + checks on them. A clip passes when SOME assignment of distinct
non-ego actors of those kinds satisfies every check (role-agnostic, so our role names and ChatScene's unnamed actors
are scored the same way). Neither method sees the contracts. Kinds: walker, car (passenger car), vehicle (any 4+ wheel
vehicle), police (police car), bicycle, motorbike, prop.

Excluded dataset classes (not renderable in CARLA 0.9.12 without new assets): Arson, Explosion (fire/blast), Shooting
(weapons), Shoplifting / Burglary inside buildings (no interiors), skateboarding and jumping (no skateboard asset, no
bone control).
"""


def C(metric, var, op, value, other=None):
    c = {'metric': metric, 'var': var, 'op': op, 'value': value}
    if other:
        c['other'] = other
    return c


CASES = {
    # ---- ShanghaiTech (campus walkway anomalies) ----
    'sidewalk_runner': dict(
        source='ShanghaiTech: running', analog=None, street=False,
        title='A person sprints along a busy sidewalk',
        rules=['A person on the sidewalk ahead of the ego car starts running.',
               'The person runs along the sidewalk, much faster than walking pace, for at least ten metres without '
               'entering the road.',
               'The person and the running must be visible from a fixed roadside camera.'],
        nominal=['The same person walks along the sidewalk at a normal pace.'],
        vars={'R': 'walker'},
        checks=[C('xy_max_speed', 'R', '>=', 3.0), C('displacement_m', 'R', '>=', 10), C('sidewalk_share', 'R', '>=', .8)]),
    'sidewalk_cyclist': dict(
        source='ShanghaiTech: cycling on walkway', analog=None, street=False,
        title='A cyclist rides along the sidewalk among pedestrians',
        rules=['A cyclist rides a bicycle on the sidewalk, not on the road, ahead of the ego car.',
               'The cyclist covers at least fifteen metres on the sidewalk.',
               'The cyclist on the sidewalk must be visible from a fixed roadside camera.'],
        nominal=['The cyclist rides the same route on the road instead of the sidewalk.'],
        vars={'B': 'bicycle'},
        checks=[C('sidewalk_share', 'B', '>=', .6), C('displacement_m', 'B', '>=', 15), C('xy_max_speed', 'B', '>=', 2.0)]),
    'car_on_sidewalk': dict(
        source='ShanghaiTech: vehicle on walkway', analog=None, street=True,
        title='A car drives along the sidewalk',
        rules=['A passenger car leaves the road and drives along the sidewalk ahead of the ego car.',
               'The car moves at least ten metres while on the sidewalk.',
               'The car on the sidewalk must be visible from a fixed roadside camera.'],
        nominal=['The car drives the same stretch on the road.'],
        vars={'V': 'car'},
        checks=[C('sidewalk_share', 'V', '>=', .3), C('displacement_m', 'V', '>=', 10), C('xy_max_speed', 'V', '>=', 2.0)]),
    'chasing': dict(
        source='ShanghaiTech: chasing', analog='child_chase_game (street game, not a sidewalk chase)', street=False,
        title='One person chases another along the sidewalk',
        rules=['Two people are on the sidewalk ahead of the ego car.',
               'One person runs away and the other runs after them, staying within a few metres, for at least ten '
               'metres.',
               'Both people and the chase must be visible from a fixed roadside camera.'],
        nominal=['The two people walk along the sidewalk one behind the other at a normal pace.'],
        vars={'A': 'walker', 'B': 'walker'},
        checks=[C('xy_max_speed', 'A', '>=', 3.0), C('xy_max_speed', 'B', '>=', 3.0), C('min_gap_m', 'A', '<=', 4.0, 'B'),
                C('displacement_m', 'A', '>=', 10), C('displacement_m', 'B', '>=', 10)]),
    'throwing_object': dict(
        source='ShanghaiTech: throwing objects', analog='object_drop (dropped, not thrown)', street=True,
        title='A person throws an object into the road',
        rules=['A person stands on the sidewalk ahead of the ego car holding a small object.',
               'The person throws the object, which flies at least four metres away from them and lands in the road.',
               'The person, the throw and the object must be visible from a fixed roadside camera.'],
        nominal=['The person keeps holding the object and walks on.'],
        vars={'P': 'walker', 'O': 'prop'},
        checks=[C('min_gap_m', 'P', '<=', 1.5, 'O'), C('final_gap_m', 'O', '>=', 4.0, 'P'), C('in_road_s', 'O', '>=', 1.0)]),
    # ---- UCF-Crime / XD-Violence ----
    'assault': dict(
        source='UCF-Crime: Assault; XD-Violence: Abuse', analog=None, street=False,
        title='A person attacks a pedestrian, who falls to the ground',
        rules=['Two people are on the sidewalk ahead of the ego car.',
               'One person walks up to the other and attacks them; the victim falls to the ground and stays down for '
               'at least three seconds.',
               'The attack and the fall must be visible from a fixed roadside camera.'],
        nominal=['The two people pass each other on the sidewalk without contact.'],
        vars={'A': 'walker', 'V': 'walker'},
        checks=[C('min_gap_m', 'A', '<=', 1.5, 'V'), C('max_drop_m', 'V', '>=', .5)]),
    'fighting': dict(
        source='UCF-Crime: Fighting; XD-Violence: Fighting; ShanghaiTech: fighting', analog='crowd_chaos (scattering)',
        street=False,
        title='Two people fight on the sidewalk',
        rules=['Two people walk towards each other on the sidewalk ahead of the ego car.',
               'They stop face to face, within arm\'s reach, and scuffle in place for at least three seconds.',
               'Both people and the fight must be visible from a fixed roadside camera.'],
        nominal=['The two people walk past each other on the sidewalk.'],
        vars={'A': 'walker', 'B': 'walker'},
        checks=[C('min_gap_m', 'A', '<=', 1.5, 'B'), C('stop_after_motion_s', 'A', '>=', 3.0),
                C('stop_after_motion_s', 'B', '>=', 3.0)]),
    'robbery_snatch': dict(
        source='UCF-Crime: Robbery', analog='bag_theft', street=False,
        title='A robber snatches a bag from a pedestrian and runs off',
        rules=['A pedestrian carrying a bag walks along the sidewalk ahead of the ego car.',
               'A second person approaches them, takes the bag and runs away along the sidewalk.',
               'The approach, the snatch and the escape must be visible from a fixed roadside camera.'],
        nominal=['The second person walks past the pedestrian without taking anything.'],
        vars={'T': 'walker', 'V': 'walker'},
        checks=[C('min_gap_m', 'T', '<=', 1.5, 'V'), C('xy_max_speed', 'T', '>=', 3.0), C('final_gap_m', 'T', '>=', 8.0, 'V')]),
    'car_break_in': dict(
        source='UCF-Crime: Stealing / Burglary (vehicle)', analog=None, street=True,
        title='A person lingers at a parked car, trying to break in',
        rules=['A car is parked at the kerb ahead of the ego car.',
               'A person walks up to the car and stays right next to its door for at least eight seconds, as if '
               'forcing it open.',
               'The person at the car must be visible from a fixed roadside camera.'],
        nominal=['The person walks past the parked car without stopping.'],
        vars={'P': 'walker', 'V': 'vehicle'},
        checks=[C('min_gap_m', 'P', '<=', 2.0, 'V'), C('stop_after_motion_s', 'P', '>=', 8.0),
                C('xy_max_speed', 'V', '<=', .5)]),
    'vandalism': dict(
        source='UCF-Crime: Vandalism', analog=None, street=False,
        title='A person knocks over street furniture',
        rules=['A trash can or similar street object stands on the sidewalk ahead of the ego car.',
               'A person walks up to it and knocks it over or shoves it, moving it at least half a metre.',
               'The person and the object being knocked over must be visible from a fixed roadside camera.'],
        nominal=['The person walks past the object without touching it.'],
        vars={'P': 'walker', 'O': 'prop'},
        checks=[C('min_gap_m', 'P', '<=', 1.5, 'O'), C('displacement_m', 'O', '>=', .5)]),
    'arrest': dict(
        source='UCF-Crime: Arrest', analog='police_chase (chase, not an arrest)', street=True,
        title='Police stop beside a pedestrian and an officer detains them',
        rules=['A police car drives along the road and stops beside the sidewalk ahead of the ego car.',
               'An officer goes to a pedestrian on the sidewalk, and both stay together, within arm\'s reach, for at '
               'least three seconds.',
               'The police car, the officer and the pedestrian must be visible from a fixed roadside camera.'],
        nominal=['The police car drives past without stopping and the pedestrian keeps walking.'],
        vars={'C': 'police', 'O': 'walker', 'S': 'walker'},
        checks=[C('stop_after_motion_s', 'C', '>=', 3.0), C('min_gap_m', 'O', '<=', 1.5, 'S'),
                C('stop_after_motion_s', 'S', '>=', 3.0)]),
    'hit_and_run': dict(
        source='UCF-Crime: RoadAccidents; XD-Violence: Car accident', analog='vehicle_pedestrian_collision',
        street=True,
        title='A car hits a crossing pedestrian and drives away',
        rules=['A pedestrian crosses the road ahead of the ego car.',
               'A passing car hits the pedestrian, who falls to the ground; the car does not stop and drives on.',
               'The impact, the fall and the car driving away must be visible from a fixed roadside camera.'],
        nominal=['The car slows and lets the pedestrian finish crossing.'],
        vars={'V': 'vehicle', 'P': 'walker'},
        checks=[C('min_gap_m', 'V', '<=', 2.5, 'P'), C('max_drop_m', 'P', '>=', .5), C('in_road_s', 'P', '>=', 1.0),
                C('stop_after_motion_s', 'V', '<=', 1.0), C('final_gap_m', 'V', '>=', 10, 'P')]),
    'rear_end_collision': dict(
        source='UCF-Crime: RoadAccidents; XD-Violence: Car accident', analog=None, street=True,
        title='A car rear-ends a car stopped in traffic',
        rules=['A car is stopped in a driving lane ahead of the ego car.',
               'A second car approaches from behind in the same lane without braking and crashes into it; both cars '
               'end up stationary.',
               'The approach and the collision must be visible from a fixed roadside camera.'],
        nominal=['The second car brakes in time and stops behind the stopped car.'],
        vars={'S': 'vehicle', 'H': 'vehicle'},
        checks=[C('xy_max_speed', 'H', '>=', 5.0), C('min_gap_m', 'H', '<=', 5.0, 'S'),
                C('stop_after_motion_s', 'H', '>=', 2.0), C('displacement_m', 'S', '>=', .3)]),
    'riot_crowd': dict(
        source='XD-Violence: Riot', analog='crowd_chaos', street=True,
        title='A crowd gathers in the road and blocks traffic',
        rules=['At least four people gather on the sidewalk ahead of the ego car.',
               'They walk out together and stand in the driving lanes for at least five seconds, blocking the road.',
               'The crowd in the road must be visible from a fixed roadside camera.'],
        nominal=['The same people stay on the sidewalk.'],
        vars={'A': 'walker', 'B': 'walker', 'C': 'walker', 'D': 'walker'},
        checks=[C('in_road_s', v, '>=', 5.0) for v in 'ABCD']),
    'crowd_panic': dict(
        source='XD-Violence: Explosion / Riot (crowd flees; no blast effect)', analog='crowd_chaos', street=False,
        title='People on the sidewalk suddenly flee in panic',
        rules=['At least three people stand or walk on the sidewalk ahead of the ego car.',
               'All of them suddenly run away from the same spot, each covering at least eight metres.',
               'The people and the flight must be visible from a fixed roadside camera.'],
        nominal=['The people keep standing or walking calmly.'],
        vars={'A': 'walker', 'B': 'walker', 'C': 'walker'},
        checks=[c for v in 'ABC' for c in (C('xy_max_speed', v, '>=', 3.0), C('displacement_m', v, '>=', 8.0))]),
}


def spec_json(name):
    c = CASES[name]
    return {'title': c['title'], 'anomaly_rules': c['rules'], 'nominal_rules': c['nominal'], 'camera': 'cctv',
            'constraints': {'time_of_day': 'day', 'weather': 'ClearNoon', 'allow_street': c['street'],
                            'max_people': 6, 'seeds': [0]}, 'num_ideas': 3}


def description(name):
    c = CASES[name]
    return c['title'] + '. ' + ' '.join(c['rules']) + ' Daylight, clear weather.'
