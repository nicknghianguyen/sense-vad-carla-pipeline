"""Opt-in generation guidance distilled from failed runs; no complete task scripts."""
import json


def contracts(cfg):
    return ('\nEvaluator-owned mandatory checks (cannot be omitted or weakened; $main is your main_role):\n'
            + json.dumps(cfg.required_checks, indent=1) +
            '\nUse these metrics for duration/order requirements. in_road_s does NOT prove a stop. '
            'max_speed <= 0.5 is NOT a valid test of a car that must drive and then stop. '
            'Do not demand crossed_road when the request is to stop in the nearest driving lane.\n')


API_NOTES = """
Typed CARLA API and timing notes (iteration 2):
- t in update(self, i, t) is TICKS, not seconds. elapsed_s = t / self.ctx.fps, only after checking t is not None.
  dt = 1.0 / self.ctx.fps. ctx.sim_dt does not exist. Durations in key() and AFTER are SECONDS.
- kit.car_pool(world) returns car blueprint ID STRINGS. kit.BIKES contains the three bicycle ID STRINGS.
  Select from kit.BIKES for a cyclist, never car_pool. Resolve the string once with
  bp = ctx.world.get_blueprint_library().find(self.vehicle_id). try_spawn_actor requires this bp OBJECT.
  There is no carla.BlueprintLibrary.Blueprint class. No isinstance check is needed.
- s.at(a, d, z=0.3) supplies spawn clearance above ground for a bicycle. s.at(a,d) with no clearance
  can fail to spawn. A car can use wp=s.lane_point(a), then wp.transform.location+carla.Location(z=0.4).
  Always register spawned actors with ctx.sess.register(actor), and fail if actor is None.
- s.axis_at(location), s.axis, s.to_road_at(location) are Vector3D, with x/y/z but NO .rotation.
  Build carla.Rotation(yaw=kit.yaw_of(vector)). wp.transform.rotation is valid for a Waypoint.
- Spawn forward traffic with yaw=kit.yaw_of(s.axis), and drive with direction=+1.0. +180 and -1 are
  for ONCOMING traffic, not an actor ahead traveling in the same direction as the ego.
- If the event stays in a driving lane, obtain its actual centre offset with
  d_lane = s.kerb_dist(s.lane_point(a).transform.location), not an arbitrary 2-4m offset.
- Use LAYOUTS=[('right',False)] for explicitly right-sidewalk / forward-lane requests.
- Keep the complete moving, transition and hold phases inside the CCTV area, and fit AFTER to them.
  key() must refer to the actual event location/time; don't subtract along-road travel for perpendicular crossing.
- Actor types are recorded by the harness. A car named 'cyclist' will fail the bicycle check.
"""


TIMING_NOTES_V3 = """
Scene clock and space (iteration 3; the runner, not your code, decides when the ego arrives):
- The ego starts far away and reaches the site later. update(i, t) gets t=None until the TRIGGER. Before it,
  hold every scripted actor at its start pose (set_transform / kit.stand / rider.drive(..., brake=True)):
  never advance a choreography on your own timer from frame 0. Afterwards elapsed_s = t / self.ctx.fps.
- key() returns (key_s, key_a): key_s = SECONDS AFTER THE TRIGGER when the key moment happens (e.g. braking
  onset, first swerve, stepping into the lane); key_a = ALONG-POSITION where it happens. The runner fires the
  trigger so that the ego is VIEW_GAP (25 m) before key_a at key_s. Compute both from the same drawn values the
  choreography uses; key_a is where the actor IS at key_s, never a point behind its start.
- Along-positions a are metres from the site centre. The site road only spans
  a_min = 3 - s.s_mid .. a_max = s.road_len - s.s_mid - 3 (often only about -25..+25); beyond it lie junctions
  and other roads. Compute a_min/a_max in setup() and keep the actor's WHOLE path (start, travel, stop) inside.
- The ego passes the site at only 3.3-4.4 m/s (12-16 km/h). An actor that travels ahead of the ego must move
  at roughly 4-6 m/s, or it outruns both the ego and the road within seconds.
- Distance budget: travel = speed * duration. Draw speed and durations so it fits in a_min..a_max.
- cctv_focus() must cover the whole post-trigger path: (a_start - 3, a_end + 5, d_lo, d_hi), with d around the
  actor's lane offset for road actors. The CCTV only counts the actor as visible within 40 m.
- Call self.mark_start(i) on the exact tick of the transition into the anomalous phase, inside the branch
  that performs the transition (only the anomaly variant labels). Never guard it with a condition that the
  transition makes unreachable. Call self.mark_end(i) when the anomalous behaviour is over, if it ends.
"""

CAR_NOTES_V3 = """
Scripted car ahead of the ego (iteration 3): spawn ONE passenger car from kit.car_pool in the ego lane
(wp = s.lane_point(a0); d_lane = s.kerb_dist(wp.transform.location)), set_simulate_physics(False).
Draw v = uniform(4.5, 5.5) m/s, drive_s = uniform(3.0, 4.0), brake_s = uniform(0.8, 1.2), key_a near 0.
Then a0 = key_a - v * drive_s. Position as a pure function of elapsed_s (no accumulated timers):
  t is None            -> a = a0 (hold at start)
  elapsed < drive_s    -> a = a0 + v * elapsed                       (both variants)
  anomaly, braking     -> a = key_a + v*tb - 0.5*(v/brake_s)*tb**2 with tb = min(elapsed-drive_s, brake_s)
  anomaly, after brake -> a = key_a + 0.5 * v * brake_s (stopped; hold to the end, AFTER >= drive_s+brake_s+6)
  nominal              -> a = a0 + v * elapsed (keeps going)
key() = (drive_s, key_a). mark_start(i) on the first tick with elapsed >= drive_s (anomaly only).
Check a0 >= a_min and the stop point <= a_max. cctv_focus = (a0 - 3, key_a + 0.5*v*brake_s + 5, d_lane-2.5, d_lane+2.5).
"""

BIKE_NOTES_V3 = """
Cyclist (iteration 3): kit.Rider follows only about 60% of a commanded lateral amplitude, and a weave below
~1 m peak-to-peak is not measurable. Command amplitude uniform(1.2, 1.5) m and period uniform(3.0, 4.0) s for the
anomaly, 2-3 full periods. Keep speed ~3.5 m/s (kmh ~ 12) so the whole weave (speed * duration) stays within
a_min..a_max and inside cctv_focus; start the bike about 8-10 m ahead of key_a's ego position.
"""


def motion_notes(spec, revision=2):
    text = (' '.join(spec.anomaly_rules) + ' ' + spec.title).lower()
    notes = API_NOTES
    if revision >= 3:
        notes += TIMING_NOTES_V3
        if ('car' in text or 'vehicle' in text) and ('brak' in text or 'stop' in text):
            notes += CAR_NOTES_V3
        if 'cyclist' in text or 'bicycle' in text:
            notes += BIKE_NOTES_V3
    if 'cyclist' in text or 'bicycle' in text:
        notes += """
For a physical bicycle, use kit.Rider(ctx, self.bike, kmh, max_thr=0.8). Before the trigger,
rider.drive(d_lane, brake=True, direction=+1.0). During travel use rider.drive(target_d, direction=+1.0).
For alternating lateral motion, target_d = d_lane + amplitude * math.sin(2*math.pi*elapsed_s/period_s),
with period long enough for the steering controller to follow (several seconds), and a lane-safe amplitude.
The ordinary variant uses d_lane. Track the BICYCLE actor, not an invented separate walker rider.
"""
    if revision < 3 and ('car' in text or 'vehicle' in text) and ('brak' in text or 'stop' in text):
        notes += """
For controlled car speed/stop choreography, physics-off movement is supported: set_simulate_physics(False)
after spawning; store an along-position self.a and advance self.a += speed_mps / ctx.fps once per tick.
Use s.at(self.a, self.d_lane, 0.35) and carla.Rotation(yaw=kit.yaw_of(s.axis_at(location))) in set_transform.
Keep a positive-speed phase for several seconds before braking, then ramp to zero and HOLD zero for >3 s.
The nominal variant keeps moving. Account for pre-trigger vehicle placement so it does not block ego arrival.
Both variants must spawn identically; no variant branch in setup. Position-based checks measure scripted speed.
"""
    if ('pedestrian' in text or 'walker' in text) and 'stop' in text:
        notes += """
A request to stop INSIDE A LANE is different from crossing the whole road. Compute the nearest Driving lane
centre offset once: target_d = s.kerb_dist(s.lane_point(self.start_a).transform.location).
Use mutually exclusive wait / crossing / hold phases. When kerb_dist(walker.location) reaches target_d,
switch permanently to hold and issue kit.stand each tick; never issue another walk command in that tick.
Hold for at least the required duration plus a small margin before the clip ends. Do not use road_width as
the stopping threshold: road_width is the FAR kerb and will make the pedestrian cross the entire road.
ALLOW_STREET=True. A fixed cross direction from s.to_road_at(loc) walks across; self.go walks ALONG the road.
The nominal variant remains on the original sidewalk. Include the target lane in cctv_focus().
"""
    return notes
