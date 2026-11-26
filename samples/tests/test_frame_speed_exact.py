"""Faster frame work that draws the same bytes as before (living._add_light,
compose.paste_warped). Each test keeps the earlier code as its reference."""
import zlib
from code.studio_engine import compose, living
from code.studio_engine.compose import cv2

import numpy as np
import pytest


def _add_light_before(frame, light, color=living.LIGHT):
    h, w = frame.shape[:2]
    full = cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR)
    added = cv2.merge([full * float(c) for c in color])
    cv2.add(frame, added.astype(np.uint8), dst=frame)


def _light(rng, sh, sw, kind):
    light = rng.random((sh, sw), dtype=np.float32)
    if kind == "faint":            # under a level everywhere: nothing to add
        return light * np.float32(0.9 / 255.0)
    if kind == "band":             # a passing band: rows of light, the rest under a level
        light *= np.float32(0.002)
        lo = int(rng.integers(0, sh - 3))
        light[lo:lo + int(rng.integers(1, 12))] = rng.random((1, sw), dtype=np.float32) * 0.8
        return light
    if kind == "edges":            # light only at the top and bottom rows
        light[:] = 0
        light[0] = 0.7
        light[-1] = 0.5
        return light
    if kind == "bright":           # past white: saturates
        return light * np.float32(2.5)
    return light * np.float32(0.6)


@pytest.mark.parametrize("kind", ["spread", "faint", "band", "edges", "bright"])
@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (641, 359)])
def test_candlelight_adds_the_same_bytes(kind, size):
    rng = np.random.default_rng(zlib.crc32(f"{kind}{size}".encode()))
    h, w = size
    for _ in range(4):
        frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        light = _light(rng, max(8, h // living.SCALE), max(8, w // living.SCALE), kind)
        color = living.LIGHT if rng.random() < 0.5 else (rng.random(3) * 255).astype(np.float32)
        before, after = frame.copy(), frame.copy()
        _add_light_before(before, light, color)
        living._add_light(after, light, color)
        assert np.array_equal(before, after)


def _paste_warped_before(dst, src_rgba, scale, center_x, center_y, clip):
    sh, sw = src_rgba.shape[:2]
    out_w, out_h = sw * scale, sh * scale
    left, top = center_x - out_w / 2.0, center_y - out_h / 2.0
    cx, cy, cw, ch = clip
    x0, y0 = max(int(np.floor(left)), cx, 0), max(int(np.floor(top)), cy, 0)
    x1 = min(int(np.ceil(left + out_w)), cx + cw, dst.shape[1])
    y1 = min(int(np.ceil(top + out_h)), cy + ch, dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    tx, ty = left - x0 + 0.5 * scale - 0.5, top - y0 + 0.5 * scale - 0.5
    matrix = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)
    warped = cv2.warpAffine(src_rgba, matrix, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    target = dst[y0:y1, x0:x1]
    alpha = warped[..., 3]
    h, w = alpha.shape
    inner = (slice(2, max(2, h - 2)), slice(2, max(2, w - 2)))
    if h > 4 and w > 4 and alpha[inner].min() == 255:
        target[inner] = warped[inner][..., :3]
        for rows, cols in ((slice(0, 2), slice(0, w)), (slice(h - 2, h), slice(0, w)),
                           (slice(2, h - 2), slice(0, 2)), (slice(2, h - 2), slice(w - 2, w))):
            compose._blend_rgba_into(target[rows, cols], warped[rows, cols])
    else:
        compose._blend_rgba_into(target, warped)


@pytest.mark.parametrize("opaque", [True, False])
def test_a_picture_is_pasted_with_the_same_bytes(opaque):
    rng = np.random.default_rng(7 if opaque else 8)
    for _ in range(12):
        sh, sw = int(rng.integers(40, 400)), int(rng.integers(40, 400))
        src = rng.integers(0, 256, (sh, sw, 4), dtype=np.uint8)
        src[..., 3] = 255 if opaque else rng.integers(0, 256, (sh, sw), dtype=np.uint8)
        src[0, :, 3] = src[-1, :, 3] = src[:, 0, 3] = src[:, -1, 3] = 0  # the transparent rim
        frame = rng.integers(0, 256, (640, 360, 3), dtype=np.uint8)
        scale = float(rng.uniform(0.4, 1.6))
        args = (scale, float(rng.uniform(0, 360)), float(rng.uniform(0, 640)),
                (int(rng.integers(0, 40)), int(rng.integers(0, 40)), 320, 600))
        before, after = frame.copy(), frame.copy()
        _paste_warped_before(before, src, *args)
        compose.paste_warped(after, src, *args)
        assert np.array_equal(before, after)
