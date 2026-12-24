import unittest

from agentic.heldout import evaluate as E
from agentic.heldout.specs import C


def labels(actors, n=80, dt=.1):
    """actors: {role: (blueprint, f(i) -> (x, y, z))}; ego parked far away."""
    T = [[['ego', 500.0, 500.0, 0.0, 0.0]] + [[r, *f(i), 0.0] for r, (_, f) in actors.items()] for i in range(n)]
    return {'tracks': T, 'sim_dt': dt, 'trigger_frame': 0,
            'actor_types': {r: bp for r, (bp, _) in actors.items()}}


class TestKinds(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(E.kinds('walker.pedestrian.0001'), {'walker'})
        self.assertEqual(E.kinds('vehicle.dodge.charger_police'), {'vehicle', 'police', 'car'})
        self.assertEqual(E.kinds('vehicle.carlamotors.firetruck'), {'vehicle'})
        self.assertEqual(E.kinds('vehicle.bh.crossbike'), {'bicycle'})
        self.assertEqual(E.kinds('vehicle.yamaha.yzf'), {'motorbike'})
        self.assertEqual(E.kinds('static.prop.bin'), {'prop'})


class TestScore(unittest.TestCase):
    CASE = {'vars': {'T': 'walker', 'V': 'walker'},
            'checks': [C('min_gap_m', 'T', '<=', 1.5, 'V'), C('xy_max_speed', 'T', '>=', 3.0)]}

    def test_binding_found_in_either_order(self):
        L = labels({'victim': ('walker.pedestrian.0001', lambda i: (10.0, 0.0, 1.0)),
                    'thief': ('walker.pedestrian.0002', lambda i: (10.0 - 1.0 + (0 if i < 40 else 0.4 * (i - 40)),
                                                                     0.0, 1.0))})
        r = E.score(L, self.CASE)
        self.assertTrue(r['pass'], r)
        self.assertEqual(r['binding'], {'T': 'thief', 'V': 'victim'})

    def test_distinct_actors_and_missing_kind(self):
        L = labels({'thief': ('walker.pedestrian.0002', lambda i: (0.4 * i, 0.0, 1.0))})
        r = E.score(L, self.CASE)
        self.assertFalse(r['pass'])
        self.assertIsNone(r['binding'])                  # one walker cannot fill two variables

    def test_displacement(self):
        L = labels({'p': ('walker.pedestrian.0001', lambda i: (0.2 * i, 0.0, 1.0))})
        r = E.score(L, {'vars': {'R': 'walker'}, 'checks': [C('displacement_m', 'R', '>=', 15)]})
        self.assertTrue(r['pass'], r)


if __name__ == '__main__':
    unittest.main()
