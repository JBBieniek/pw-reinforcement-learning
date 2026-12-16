"""Pixel-derived ball motion and projected paddle contact for SnapshotDDQN."""

import numpy as np

if __package__:
    from .masks import observed_objects, visual_masks
else:
    from masks import observed_objects, visual_masks


MOTION_FEATURES = (
    "ball_visible", "paddle_visible", "ball_x", "ball_y", "paddle_x",
    "velocity_valid", "ball_vx", "ball_vy",
    "landing_valid", "landing_minus_paddle_x", "time_to_contact",
)
MOTION_DIM = len(MOTION_FEATURES)
PHYSICS_FEATURES = (
    "paddle_width", "projected_contact", "previous_action", "paddle_dx",
    "bricks_left", "lives", "second_wall", "time_since_point",
)
PHYSICS_DIM = len(PHYSICS_FEATURES)
BRICK_DIM = 6 * 18
_ROW_COLORS = np.array([
    (200, 72, 72), (198, 108, 58), (180, 122, 48),
    (162, 162, 42), (72, 160, 72), (66, 72, 200),
], dtype=np.uint8)


def brick_grid(frame):
    """Occupancy of the visible mode-0 wall, top to bottom and left to right."""
    if frame.shape != (210, 160, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected native 210x160 uint8 RGB")
    # Each tile is 8x6. Ignore its border and require a majority of the
    # remaining 24 pixels, so the 2x4 ball cannot refill a missing red tile.
    tiles = frame[57:93, 8:152].reshape(6, 6, 18, 8, 3)[:, 1:5, :, 1:7]
    matches = np.all(tiles == _ROW_COLORS[:, None, None, None, :], axis=-1)
    return (matches.sum(axis=(1, 3)) > 12).astype(np.float32)


def object_motion(env, objects=None):
    features = np.zeros(MOTION_DIM, dtype=np.float32)
    ball, paddle = observed_objects(env) if objects is None else objects
    if paddle is not None:
        paddle_x = (paddle[0] + paddle[2]) / 2
        features[1] = 1
        features[4] = (paddle_x - 79.5) / 79.5
    if ball is None:
        return features
    x, y = (ball[0] + ball[2]) / 2, (ball[1] + ball[3]) / 2
    features[0] = 1
    features[2] = (x - 79.5) / 79.5
    features[3] = (y - 104.5) / 104.5

    signals = env.get_wrapper_attr("signals")
    history = signals.history
    if len(history) < 5 or history[-1] != (signals.frame, x, y):
        return features
    start, x0, y0 = history[0]
    duration = signals.frame - start
    if duration < 4:
        return features
    vx, vy = (x - x0) / duration, (y - y0) / duration
    if abs(vx) > 8 or abs(vy) > 8:
        return features

    previous_x, previous_y = x0, y0
    for frame, px, py in history[1:]:
        if (px - previous_x) * vx < 0 or (py - previous_y) * vy < 0:
            return features
        dt = frame - start
        if max(abs(px - x0 - vx * dt), abs(py - y0 - vy * dt)) > 1.25:
            return features
        previous_x, previous_y = px, py

    features[5:8] = 1, vx / 8, vy / 8
    if paddle is not None and 100 <= y <= 187 and vy > 0:
        frames_to_contact = (187 - y) / vy
        projected = x + vx * frames_to_contact
        wall_to_wall = 141.0
        folded = (projected - 9.0) % (2 * wall_to_wall)
        landing_x = 9.0 + min(folded, 2 * wall_to_wall - folded)
        features[8:] = (
            1,
            (landing_x - paddle_x) / 144,
            frames_to_contact / (30 + frames_to_contact),
        )
    return features


def physics_features(env, paddle, motion, grid):
    signals = env.get_wrapper_attr("signals")
    width = paddle[2] - paddle[0] + 1 if paddle is not None else 0
    # Signed horizontal offset in paddle half-widths. Zero also means
    # unavailable, distinguished by landing_valid in the original inputs.
    contact = 2 * 144 * motion[9] / width if width and motion[8] else 0.0
    action = signals.prev_action
    return np.array([
        width / 16, np.clip(contact, -2, 2),
        -1.0 if action is None else action / 3,
        np.clip(signals.paddle_dx / 24, -1, 1),
        grid.mean(), signals.lives / 5,
        float(env.get_wrapper_attr("raw_score") >= 432),
        signals.since_point / (100 + signals.since_point),
    ], dtype=np.float32)


def motion_observation(env, raw_obs, *, brick_map=False, extra_physics=False):
    images = visual_masks(env, raw_obs)
    objects = observed_objects(env)
    motion = object_motion(env, objects)
    if not (brick_map or extra_physics):
        return images, motion
    frame = getattr(env, "snapshot_frame", None)
    grid = brick_grid(frame if frame is not None else env.unwrapped.ale.getScreenRGB())
    parts = [motion]
    if extra_physics:
        parts.append(physics_features(env, objects[1], motion, grid))
    if brick_map:
        parts.append(grid.ravel())
    return images, np.concatenate(parts)
