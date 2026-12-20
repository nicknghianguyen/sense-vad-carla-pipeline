title: a person falls / collapses (scripted, no ragdoll)
keywords: fall, collapse, faint, trip, hit, knocked, lying, drunk, stagger
source: abnormal_person_behavior.py
```python
# update(), anomaly branch:
if self.fall is None and <fall moment>:
    tf = self.w.get_transform()
    self.fall = kit.Fall(self.ctx, self.w, tf.get_forward_vector(), self.ctx.ticks(0.9))
    self.mark_start(i)
if self.fall is not None:
    self.fall.update()                                    # every tick until the end; never walk() a fallen walker
# kit.Fall(ctx, walker, direction, ticks=None, backward=False): direction = where the body falls
```
