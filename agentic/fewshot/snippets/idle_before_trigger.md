title: nobody stands frozen before the trigger
keywords: *
source: scene_template.py, unattended_bag.py
```python
# setup(): one Idler per scripted walker (own integer seed, so it adds no draw to self.rng)
self.idler = kit.Idler(self.ctx, self.w, self.start_a, self.d, self.ctx.args.seed * 7919 + 17)
# update():
if self.phase == 'wait':
    self.idler.update(self.kerb, i)                      # short strolls around (start_a, d)
    if t is not None and t >= self.ctx.ticks(self.lead):
        self.phase = 'go'
    return self.phase
```
