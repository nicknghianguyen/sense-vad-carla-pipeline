title: a walker carries a prop and puts it down (it stays on the ground)
keywords: bag, box, case, suitcase, package, prop, carry, drop, left behind, unattended, abandon, put down, object
source: unattended_bag.py
```python
# setup(): prop ids come from the server list exactly, e.g. 'static.prop.shoppingbag', 'static.prop.box01'
self.bag = kit.spawn_prop(self.ctx, self.bag_id, s.at(self.start_a, self.d, 1.0))
self.hold = kit.PropOnHand(self.bag, self.w, 'crl_hand__R', dt=self.ctx.args.sim_dt)
self.lower = None
# update(): every tick
if self.lower is None:
    self.hold.update()                                    # prop follows the hand
else:
    self.lower.update()                                   # prop settles on the ground, then stays
if self.anomaly and self.lower is None and <put-down moment>:
    dest = s.at(self.drop_a, self.drop_d)
    self.lower = kit.Lower(self.bag, dest, self.ctx.ticks(0.5), ground_z=kit.ground_z_at(self.ctx, dest, s.ground_z))
    self.mark_start(i)
```
