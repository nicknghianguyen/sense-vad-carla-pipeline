"""cyclist_bag_abandonment: a cyclist with a bag on the rack pulls over at the kerb, puts the bag down on the
sidewalk and rides off without it.

Ported from the phase-1 notebook bike-bag/scenario1.ipynb (bag kept relative to the bike, then dropped after a delay) and
nominal_bag/bike_normal.ipynb (bag glued to the rack, P speed controller). Optimised: the rack offset is in the
bike's own frame (the notebooks added world-axis offsets, which only work for one heading), bike IDs instead
of list indices 26/29/31, steering follows the kerb line, tick-based timing, and a nominal twin with the same
stop.

Anomaly : cyclist rides ahead of the ego along the kerb, stops, the bag is set down on the sidewalk edge, the
          cyclist rides away and leaves it.
Nominal : same ride and same short stop at the kerb; the bag stays on the rack.
Label   : anomaly from the bag leaving the rack to the end of the clip.
"""
import math

import kit

BAGS = ['static.prop.briefcase', 'static.prop.shoppingbag']    # the travelcase hangs below the rack


class CyclistBag(kit.Scene):
    NAME = CATEGORY = 'cyclist_bag_abandonment'
    WEATHERS = ['ClearNoon', 'CloudySunset', 'WetNoon', 'ClearSunset', 'CloudyNoon']
    AFTER, HOLD = 31.0, 21.0                     # 2026-10-21: +5 s with the later key moment
    STOP_BACK = 13.0
    # right kerb: rides with the ego; left kerb: mirrored, so it rides toward the ego in the oncoming lane (legal)
    LAYOUTS = [('right', False), ('left', True)]
    DESCRIPTION = {'anomaly': 'a cyclist stops at the kerb, leaves a bag on the sidewalk and rides away',
                   'nominal': 'a cyclist with a bag on the rack stops briefly at the kerb and rides on'}

    def randomize(self):
        r = self.rng
        self.bike_id = r.choice(kit.BIKES)
        self.bag_id = r.choice(BAGS)
        self.kmh = r.uniform(12.0, 16.0)
        self.start_a = r.uniform(-7.0, -4.0)
        self.stop_a = r.uniform(5.0, 9.0)
        self.line = r.uniform(0.6, 0.9)               # metres from the kerb
        self.stop_s = r.uniform(2.5, 3.5)
        self.lead = r.uniform(0.5, 1.5)

    def setup(self):
        s = self.site
        self.bike = self.ctx.world.try_spawn_actor(
            self.ctx.world.get_blueprint_library().find(self.bike_id),
            kit.carla.Transform(s.at(self.start_a, self.line, 0.3), kit.carla.Rotation(yaw=kit.yaw_of(s.axis))))
        if self.bike is None:
            raise RuntimeError('bike could not be spawned')
        self.ctx.sess.register(self.bike)
        self.bag = kit.spawn_prop(self.ctx, self.bag_id, s.at(self.start_a, self.line, 1.2))
        self.rack = kit.PropOnVehicle(self.bag, self.bike)
        self.rider = kit.Rider(self.ctx, self.bike, self.kmh)
        self.tracked = [('bike', self.bike), ('bag', self.bag)]
        self.phase, self.k, self.lower, self.drop_k = 'wait', 0, None, None

    def update(self, i, t):
        s = self.site
        ego = getattr(self, 'ego', None)
        if ego is not None:      # until the bag is down, the ego waits at the viewing distance (bike late: 008)
            ego.cap_s = None if self.drop_k is not None else ego.route_s(self.bag.get_location()) - self.view_dist()
        if self.lower is None:
            self.rack.update()
        else:
            self.lower.update()
        if self.phase == 'wait':
            self.rider.drive(self.line, brake=True)
            if t is not None and t >= self.ctx.ticks(self.lead):
                self.phase = 'ride'
            return self.phase
        a = s.along(self.bike.get_location())
        if self.phase == 'ride':
            near = a > self.stop_a - 6.0
            self.rider.drive(self.line, kmh=6.0 if near else None, brake=a >= self.stop_a)
            if a >= self.stop_a and kit.su.speed(self.bike) < 0.3:
                self.phase, self.k = 'stop', 0
        elif self.phase == 'stop':
            self.k += 1
            self.rider.drive(self.line, brake=True)
            # 2026-10-21: the bag goes down when the ego can see it (it used to drop 2-5.6 s after the planned key
            # moment, with the ego 5 m away or past it); both variants wait the same way
            if self.drop_k is None and self.k >= self.ctx.ticks(0.8) and (
                    self.ego_in_view() or self.k >= self.ctx.ticks(8.0)):
                self.drop_k = self.k
                if self.anomaly:
                    bl = self.bag.get_location()
                    dest = s.at(s.along(bl), -0.35)
                    self.lower = kit.Lower(self.bag, dest, self.ctx.ticks(0.6),
                                           ground_z=kit.ground_z_at(self.ctx, dest, s.ground_z))
                    self.mark_start(i)
            if self.drop_k is not None and self.k - self.drop_k >= self.ctx.ticks(self.stop_s - 0.8):
                self.phase = 'leave'
        elif self.phase == 'leave':
            self.rider.drive(self.line)
        return self.phase

    def ego_in_view(self):
        """True once the ego is within view_dist() of the bag along its route."""
        ego = getattr(self, 'ego', None)
        if ego is None:
            return True
        return ego.route_s(self.bag.get_location()) - ego.route_s() <= self.view_dist() + 1.0

    def view_dist(self):
        """Route distance at which the bag is within ~25 deg of the dashcam axis: at least 25 m (Town03 left: the bag
        is 18 m to the side, so ~38 m)."""
        bl = self.bag.get_location()
        lat = min(kit.su.dist2d(p, bl) for p in self.ego.route)
        return max(25.0, lat / math.tan(math.radians(25.0)))

    def meta(self):
        return {'bike_model': self.bike_id, 'bag_model': self.bag_id}

    def cctv_focus(self):
        # the bike's stop and the bag left at the kerb
        return self.stop_a - 8.0, self.stop_a + 5.0, -1.0, self.line + 0.8

    def key(self):
        # +7 s (was +2): start from rest, 6 km/h for the last 6 m, stop; measured 2.1-5.6 s later than +2 s
        return self.lead + (self.stop_a - self.start_a) / (self.kmh / 3.6) + 7.0, self.stop_a


if __name__ == '__main__':
    kit.run(CyclistBag)
