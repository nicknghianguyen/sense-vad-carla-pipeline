"""The user's request: anomaly rules + which camera the anomaly must be judged in. JSON file, e.g.

{
  "title": "loitering at a parked car",
  "anomaly_rules": ["A person repeatedly circles a parked car and tries its door handles",
                    "The anomaly must start while the person is clearly visible"],
  "nominal_rules": ["The same person walks past the car without stopping"],
  "camera": "ego",                       # ego | cctv | both: the camera(s) the auditor judges
  "constraints": {"time_of_day": "day", "allow_street": false, "max_people": 4, "weather": null, "seeds": [0]},
  "num_ideas": 3
}
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CAMERAS = ('ego', 'cctv', 'both')


@dataclass
class Spec:
    title: str
    anomaly_rules: list
    camera: str = 'ego'
    nominal_rules: list = field(default_factory=list)
    constraints: dict = field(default_factory=dict)
    num_ideas: int = 3
    name: str = ''                     # optional fixed label name (snake_case); else the creator proposes one

    @property
    def views(self):
        return ['ego', 'cctv'] if self.camera == 'both' else [self.camera]

    @property
    def seeds(self):
        return list(self.constraints.get('seeds') or [0])

    def render_args(self):
        """CLI flags implied by the constraints (weather is the only one the scenes take directly)."""
        args = []
        w = self.constraints.get('weather')
        if w:
            args += ['--weather', w]
        elif self.constraints.get('time_of_day') == 'day':
            args += ['--weather', 'ClearNoon']
        elif self.constraints.get('time_of_day') == 'night':
            args += ['--weather', 'ClearNight', '--headlights', 'high']
        if self.constraints.get('site'):
            args += ['--site', self.constraints['site']]
        return args

    def as_prompt(self):
        lines = [f'Title: {self.title}', 'Anomaly rules (all must hold in the anomaly clip):']
        lines += [f'  A{k + 1}. {r}' for k, r in enumerate(self.anomaly_rules)]
        if self.nominal_rules:
            lines.append('Nominal-twin rules:')
            lines += [f'  N{k + 1}. {r}' for k, r in enumerate(self.nominal_rules)]
        lines.append(f'Camera that must show the anomaly: {self.camera} '
                     f'({"dashcam on the ego car" if self.camera == "ego" else "fixed pole CCTV camera" if self.camera == "cctv" else "both the dashcam and the CCTV"})')
        if self.constraints:
            lines.append('Constraints: ' + json.dumps({k: v for k, v in self.constraints.items() if k != 'seeds'}))
        return '\n'.join(lines)


def load_spec(path):
    d = json.loads(Path(path).read_text())
    s = Spec(**{k: d[k] for k in Spec.__dataclass_fields__ if k in d})
    if not s.anomaly_rules:
        raise ValueError('spec needs at least one anomaly rule')
    if s.camera not in CAMERAS:
        raise ValueError(f'camera must be one of {CAMERAS}')
    if s.name and not re.fullmatch(r'[a-z][a-z0-9_]{2,40}', s.name):
        raise ValueError('name must be snake_case, 3-41 chars')
    return s
