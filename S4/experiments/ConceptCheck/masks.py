"""Append binary ball and paddle masks from the current ALE screen."""

import numpy as np

if __package__:
    from .rewards import locate
else:
    from rewards import locate


def observed_objects(env):
    """Return saved boxes after a snapshot restore or locate them on the live screen."""
    restored = getattr(env, "mask_objects", None)
    if restored is not None:
        return restored
    return locate(env.unwrapped.ale.getScreenRGB())


def visual_masks(env, observation):
    """Keep the original frames and append masks on their image grid."""
    frames, height, width = observation.shape
    result = np.zeros((frames + 2, height, width), dtype=np.uint8)
    result[:frames] = observation

    native_height, native_width = 210, 160
    ball, paddle = observed_objects(env)
    if ball is not None:
        x = (ball[0] + ball[2] + 1) * width // (2 * native_width)
        y = (ball[1] + ball[3] + 1) * height // (2 * native_height)
        result[frames, max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 255
    if paddle is not None:
        left, top, right, bottom = paddle
        x0 = left * width // native_width
        x1 = ((right + 1) * width + native_width - 1) // native_width
        y0 = top * height // native_height
        y1 = ((bottom + 1) * height + native_height - 1) // native_height
        result[frames + 1, y0:y1, x0:x1] = 255
    return result
