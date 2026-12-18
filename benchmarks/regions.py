"""Standalone CPU compositing experiment. Run with Python 3.11+ and NumPy."""
from hashlib import sha256
from statistics import median
from time import perf_counter
import json
import platform
import sys

import numpy as np


def blend(canvas, layer, alpha):
    canvas[:] = canvas * (1 - alpha) + layer * alpha


def measure():
    h, w, frames = 1920, 1080, 24
    rng = np.random.default_rng(321)
    source = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    # Same RGB layer and mask. Only the caption band has nonzero opacity.
    band = np.s_[1420:1660, 90:990]
    layer = np.zeros_like(source, dtype=np.float32)
    layer[band] = rng.integers(0, 256, layer[band].shape, dtype=np.uint8)
    mask = np.zeros((h, w, 1), dtype=np.float32)
    mask[band] = rng.random(mask[band].shape, dtype=np.float32)
    tests = {"full": np.s_[:, :], "region": band}
    times = {key: [] for key in tests}

    def run(area):
        # Each output starts from the same background. Fade the overlay in.
        digest = sha256()
        elapsed = 0.0
        for frame in range(1, frames + 1):
            alpha = mask * np.float32(frame / frames)
            canvas = source.astype(np.float32)
            start = perf_counter()
            blend(canvas[area], layer[area], alpha[area])
            elapsed += perf_counter() - start
            digest.update(canvas.astype(np.uint8).tobytes())
        return elapsed * 1000, digest.hexdigest()

    for iteration in range(4):
        results = {}
        for key in (("full", "region") if iteration % 2 == 0 else ("region", "full")):
            elapsed, results[key] = run(tests[key])
            if iteration:
                times[key].append(round(elapsed, 3))
        if results["full"] != results["region"]:
            raise AssertionError("Different RGB output")
    print(json.dumps({
        "python": sys.version.split()[0], "numpy": np.__version__,
        "os": platform.system(), "frames": frames, "width": w, "height": h,
        "blend_ms": times, "median_ms": {k: median(v) for k, v in times.items()},
        "rgb_sha256": results["region"]
    }, indent=2))


if __name__ == "__main__":
    measure()
