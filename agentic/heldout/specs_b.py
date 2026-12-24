"""Held-out set B (written 2026-12-21, BEFORE any pipeline change made after the set-A held-out run).

Set A (specs.py) is used to diagnose and improve the pipeline from now on, so it becomes development data. Set B is
the final held-out test: no pipeline change may be made after looking at set-B results. Same format and kinds as
set A (see specs.py); same scoring (agentic/heldout/evaluate.py). None of these types is in set A or among the three
development cases, and none has a close analog in this repo's scene library.
"""
from agentic.heldout.specs import C

CASES = {
    'loitering': dict(
        source='ShanghaiTech / Avenue: loitering', analog=None, street=False,
        title='A person loiters on the sidewalk for a long time',
        rules=['A person walks along the sidewalk ahead of the ego car.',
               'The person stops and stays standing at the same spot for at least twelve seconds while other '
               'pedestrians pass by.',
               'The person and the long stop must be visible from a fixed roadside camera.'],
        nominal=['The person keeps walking along the sidewalk without stopping.'],
        vars={'P': 'walker'},
        checks=[C('stop_after_motion_s', 'P', '>=', 12.0), C('sidewalk_share', 'P', '>=', .8)]),
    'pickpocket_following': dict(
        source='UCF-Crime: Stealing (pickpocket stalking a victim)', analog=None, street=False,
        title='A person closely follows a pedestrian along the sidewalk',
        rules=['A pedestrian walks along the sidewalk ahead of the ego car.',
               'A second person follows directly behind them, within two metres, for at least fifteen metres.',
               'Both people must be visible from a fixed roadside camera while the following happens.'],
        nominal=['The second person walks the same way but stays far behind the first.'],
        vars={'F': 'walker', 'V': 'walker'},
        checks=[C('min_gap_m', 'F', '<=', 2.0, 'V'), C('final_gap_m', 'F', '<=', 3.0, 'V'),
                C('displacement_m', 'F', '>=', 15), C('displacement_m', 'V', '>=', 15)]),
    'motorbike_on_sidewalk': dict(
        source='ShanghaiTech: vehicles on walkway (motorcycle)', analog=None, street=True,
        title='A motorcycle rides along the sidewalk',
        rules=['A motorcycle rides on the sidewalk, not on the road, ahead of the ego car.',
               'It covers at least ten metres on the sidewalk.',
               'The motorcycle on the sidewalk must be visible from a fixed roadside camera.'],
        nominal=['The motorcycle rides the same stretch on the road.'],
        vars={'M': 'motorbike'},
        checks=[C('sidewalk_share', 'M', '>=', .5), C('displacement_m', 'M', '>=', 10), C('xy_max_speed', 'M', '>=', 2.0)]),
    'person_lying_in_road': dict(
        source='UCF-Crime: RoadAccidents (aftermath); XD-Violence: Abuse', analog=None, street=True,
        title='A person collapses and lies in the road',
        rules=['A person walks into the road ahead of the ego car.',
               'The person collapses and lies on the road surface for at least five seconds.',
               'The person lying in the road must be visible from a fixed roadside camera.'],
        nominal=['The person crosses the road normally and reaches the other side.'],
        vars={'P': 'walker'},
        checks=[C('in_road_s', 'P', '>=', 5.0), C('max_drop_m', 'P', '>=', .5)]),
    'littering_dumping': dict(
        source='UCF-Crime: Vandalism (dumping)', analog=None, street=False,
        title='A person dumps a bag of rubbish on the sidewalk and walks away',
        rules=['A person carrying a bag or box walks along the sidewalk ahead of the ego car.',
               'The person drops it on the sidewalk and walks on, leaving it at least six metres behind.',
               'The person, the drop and the abandoned object must be visible from a fixed roadside camera.'],
        nominal=['The person keeps carrying the object.'],
        vars={'P': 'walker', 'O': 'prop'},
        checks=[C('min_gap_m', 'P', '<=', 1.2, 'O'), C('final_gap_m', 'P', '>=', 6.0, 'O')]),
    'abandoned_car_in_lane': dict(
        source='UCF-Crime: RoadAccidents / Stealing (car abandoned in traffic)', analog=None, street=True,
        title='A driver stops in a traffic lane, gets out and walks away',
        rules=['A car drives along the road ahead of the ego car.',
               'It stops in the driving lane, the driver gets out and walks away at least eight metres while the car '
               'stays in the lane for at least eight seconds.',
               'The stopped car and the driver walking away must be visible from a fixed roadside camera.'],
        nominal=['The car drives on without stopping.'],
        vars={'V': 'vehicle', 'D': 'walker'},
        checks=[C('stopped_in_driving_lane_s', 'V', '>=', 8.0), C('min_gap_m', 'D', '<=', 3.0, 'V'),
                C('final_gap_m', 'D', '>=', 8.0, 'V')]),
    'grab_and_run': dict(
        source='UCF-Crime: Shoplifting / Stealing (outdoor stall)', analog=None, street=False,
        title='A person grabs goods from a sidewalk stall and runs',
        rules=['A small object such as a box or bag sits at a stall or bench on the sidewalk ahead of the ego car.',
               'A person walks up, takes it and runs away with it, carrying it at least eight metres.',
               'The grab and the escape must be visible from a fixed roadside camera.'],
        nominal=['The person walks past the stall without taking anything.'],
        vars={'P': 'walker', 'O': 'prop'},
        checks=[C('displacement_m', 'O', '>=', 8.0), C('final_gap_m', 'P', '<=', 1.5, 'O'), C('xy_max_speed', 'P', '>=', 2.8)]),
    'sideswipe_and_flee': dict(
        source='UCF-Crime: RoadAccidents; XD-Violence: Car accident (hit a parked car and flee)', analog=None,
        street=True,
        title='A car clips a parked car and drives off',
        rules=['A car is parked at the kerb ahead of the ego car.',
               'A passing car swerves into it, knocking it out of place, and then drives on without stopping.',
               'The impact and the car driving off must be visible from a fixed roadside camera.'],
        nominal=['The passing car drives past the parked car without touching it.'],
        vars={'P': 'vehicle', 'H': 'vehicle'},
        checks=[C('min_gap_m', 'H', '<=', 3.5, 'P'), C('displacement_m', 'P', '>=', .3),
                C('final_gap_m', 'H', '>=', 15, 'P'), C('stop_after_motion_s', 'H', '<=', 1.0)]),
    'road_rage': dict(
        source='XD-Violence: Fighting; UCF-Crime: Assault (road rage)', analog=None, street=True,
        title='Two drivers stop their cars and confront each other in the road',
        rules=['Two cars drive along the road ahead of the ego car.',
               'Both stop; one person from each car walks out and the two stand face to face, within arm\'s reach, '
               'for at least three seconds.',
               'The stopped cars and the confrontation must be visible from a fixed roadside camera.'],
        nominal=['Both cars drive on without stopping.'],
        vars={'A': 'vehicle', 'B': 'vehicle', 'X': 'walker', 'Y': 'walker'},
        checks=[C('stop_after_motion_s', 'A', '>=', 3.0), C('stop_after_motion_s', 'B', '>=', 3.0),
                C('min_gap_m', 'X', '<=', 1.5, 'Y'), C('in_road_s', 'X', '>=', 3.0)]),
    'bicycle_theft': dict(
        source='UCF-Crime: Stealing (bicycle)', analog=None, street=False,
        title='A person steals a parked bicycle and rides off',
        rules=['A bicycle stands parked on the sidewalk ahead of the ego car.',
               'A person walks up to it and rides it away at least ten metres.',
               'The person reaching the bicycle and riding away must be visible from a fixed roadside camera.'],
        nominal=['The person walks past the parked bicycle.'],
        vars={'B': 'bicycle', 'P': 'walker'},
        checks=[C('min_gap_m', 'P', '<=', 1.5, 'B'), C('displacement_m', 'B', '>=', 10), C('xy_max_speed', 'B', '>=', 2.0)]),
}


def spec_json(name):
    c = CASES[name]
    return {'title': c['title'], 'anomaly_rules': c['rules'], 'nominal_rules': c['nominal'], 'camera': 'cctv',
            'constraints': {'time_of_day': 'day', 'weather': 'ClearNoon', 'allow_street': c['street'],
                            'max_people': 6, 'seeds': [0]}, 'num_ideas': 3}


def description(name):
    c = CASES[name]
    return c['title'] + '. ' + ' '.join(c['rules']) + ' Daylight, clear weather.'
