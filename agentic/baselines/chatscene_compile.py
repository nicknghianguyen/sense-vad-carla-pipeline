"""Compile and sample a ChatScene artifact with its bundled Scenic (no server needed)."""
import argparse
import json
import random
import time
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    out = args.scenario.parent
    result = {'compiled': False, 'sampled': False, 'simulated': False, 'seed': args.seed}
    start = time.monotonic()
    stage = 'import'
    try:
        import numpy as np
        import scenic
        random.seed(args.seed)
        np.random.seed(args.seed)
        stage = 'compile'
        scenario = scenic.scenarioFromFile(str(args.scenario.resolve()),
                                           params={'render': 0, 'weather': 'ClearNoon'})
        result['compiled'] = True
        stage = 'sample'
        scene, iterations = scenario.generate(maxIterations=2000)
        result.update(sampled=True, iterations=iterations,
                      objects=[{'type': type(obj).__name__, 'position': list(obj.position),
                                'heading': float(obj.heading)} for obj in scene.objects])
    except Exception as exc:
        result.update(failed_stage=stage, error_type=type(exc).__name__, error=str(exc))
        (out / 'compile_traceback.txt').write_text(traceback.format_exc())
    result['wall_s'] = round(time.monotonic() - start, 3)
    (out / 'compile.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result['sampled'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
