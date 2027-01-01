"""Simulated phone gestures: what the accelerometer and gyroscope read while you draw a
gesture holding the phone like a remote (screen up, top pointing forward).

    from gesture_sim import simulate
    X, y = simulate(n_per_gesture=1000, seed=0)    # X (N, 6, 312) in the recorder's units

Run it to see one simulated take of each gesture next to one of your real ones:
    python gesture_sim.py

How a take is made:
  1. The gesture's shape in 2D (u = right, v = up): a line, a square, a zigzag, a circle.
  2. The phone's tip points along that shape, like a laser pointer on a wall: pointing
     right = turning the phone right (yaw), pointing up = raising its top (pitch).
     A little of the shape is also real arm movement (the hand travels, not just turns).
  3. From the phone's orientation over time:
       accelerometer = gravity + the hand's acceleration, seen in the phone's own axes
       gyroscope     = how fast the phone turns, in the phone's own axes
  4. Everything a person varies is random per take: grip angle (the top raised 10 to 45
     degrees, tilted sideways, the phone a bit crooked in the hand), shape size, speed,
     when it starts, how much is arm vs wrist, sensor noise.

Axes (the phone's, as phones report them): x = right edge, y = toward the top, z = out of
the screen. World: X = right, Y = forward, Z = up. At rest, screen up, the accelerometer
reads +1 g on z (gravity's push back, which is what "acceleration with g" means).
"""

import numpy as np

from gesture_data import GESTURES

RATE = 100
SAMPLES = 312
G = 9.81
ONE_G = 8192                      # recorder units: 8192 = 1 g
GYRO_LSB = 32.8 * 180 / np.pi     # recorder units per rad/s


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def min_jerk(tau):
    """Smooth 0 -> 1 with zero speed at both ends, the way people move between two points."""
    tau = np.clip(tau, 0, 1)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def polyline(points, tau):
    """Walk through the points; each segment starts and stops smoothly. tau in [0, 1]."""
    pts = np.array(points, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    edges = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
    uv = np.zeros((len(tau), 2))
    for i in range(len(seg)):
        inside = (tau >= edges[i]) & (tau <= edges[i + 1])
        local = (tau[inside] - edges[i]) / (edges[i + 1] - edges[i])
        uv[inside] = pts[i] + (pts[i + 1] - pts[i]) * min_jerk(local)[:, None]
    uv[tau > 1] = pts[-1]
    uv[tau < 0] = pts[0]
    return uv


def shape(name, tau, rng):
    """(len(tau), 2) positions u (right), v (up), about 1 unit across."""
    if name == "line_left":
        return polyline([(0.5, 0), (-0.5, 0)], tau)
    if name == "line_right":
        return polyline([(-0.5, 0), (0.5, 0)], tau)
    if name == "line_up":
        return polyline([(0, -0.5), (0, 0.5)], tau)
    if name == "line_down":
        return polyline([(0, 0.5), (0, -0.5)], tau)
    if name == "square":  # top-left, clockwise as you see it
        return polyline([(-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5)], tau)
    if name == "zigzag":  # going down, alternating sides
        turns = rng.integers(3, 5)
        side = rng.choice([-1, 1])
        pts = [(side * 0.5 * (-1) ** i, 0.5 - i / turns) for i in range(turns + 1)]
        return polyline(pts, tau)
    if name in ("circle_cw", "circle_ccw"):
        direction = 1 if name == "circle_ccw" else -1  # counterclockwise = angle grows
        start = rng.uniform(0, 2 * np.pi)
        turns = rng.uniform(0.95, 1.15)
        phi = start + direction * 2 * np.pi * turns * min_jerk(tau)
        return 0.5 * np.stack([np.cos(phi), np.sin(phi)], axis=1)
    raise ValueError(name)


def one_take(name, rng):
    t = np.arange(SAMPLES + 2) / RATE - 1 / RATE  # one extra sample each side for derivatives
    quick = name.startswith("line")
    dur = rng.uniform(0.2, 0.7) if quick else rng.uniform(0.9, 2.4)
    t0 = rng.uniform(0.2, max(0.25, 2.9 - dur))
    tau = (t - t0) / dur

    # a slow random drift of the shape's timing (people speed up and slow down)
    warp = 1 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.3, 1) * tau + rng.uniform(0, 6.3))
    tau = t0 + (t - t0) * warp
    tau = (tau - t0) / dur
    uv = shape(name, tau, rng)
    uv[:, 0] *= rng.uniform(0.7, 1.3)  # a bit wider or narrower than tall
    u, v = uv[:, 0], uv[:, 1]

    # pointing: the shape's size as an angle, plus some of it as real hand travel
    amp = np.radians(rng.uniform(12, 40))
    arm = rng.uniform(0.0, 0.25)          # meters of hand travel per unit of shape
    yaw = amp * u
    pitch0 = np.radians(rng.uniform(10, 45))
    pitch = pitch0 + amp * v
    roll = np.radians(rng.uniform(-15, 15)) + rng.uniform(-0.3, 0.3) * yaw  # wrist twists a bit

    # tiny hand tremor on the orientation
    def tremor():
        w = np.cumsum(rng.normal(0, 1, len(t)))
        w -= np.linspace(w[0], w[-1], len(t))
        return np.radians(0.6) * w / (np.abs(w).max() + 1e-9)

    yaw, pitch, roll = yaw + tremor(), pitch + tremor(), roll + tremor()

    # the phone sits a little crooked in the hand
    grip = rot_x(np.radians(rng.normal(0, 6))) @ rot_y(np.radians(rng.normal(0, 6))) @ rot_z(np.radians(rng.normal(0, 8)))

    # orientation: columns = the phone's axes in the world
    R = np.array([rot_z(-yw) @ rot_x(pt) @ rot_y(rl) @ grip for yw, pt, rl in zip(yaw, pitch, roll)])

    # hand position and its acceleration (world)
    pos = arm * np.stack([u, np.zeros_like(u), v], axis=1)
    acc_world = np.gradient(np.gradient(pos, 1 / RATE, axis=0), 1 / RATE, axis=0)
    f_world = acc_world + np.array([0, 0, G])              # what an accelerometer feels
    acc = np.einsum("tji,tj->ti", R, f_world)              # in the phone's axes: R^T f

    # angular velocity in the phone's axes: R^T dR/dt is the cross-product matrix of omega
    dR = np.gradient(R, 1 / RATE, axis=0)
    W = np.einsum("tji,tjk->tik", R, dR)
    gyro = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], axis=1)

    acc, gyro = acc[1:-1], gyro[1:-1]
    acc = acc + rng.normal(0, 0.012 * G, acc.shape)
    gyro = gyro + rng.normal(0, np.radians(0.6), gyro.shape) + rng.normal(0, np.radians(0.8), 3)
    out = np.concatenate([acc / G * ONE_G, gyro * GYRO_LSB], axis=1).T
    return np.clip(np.round(out), -32767, 32767)


def simulate(n_per_gesture=1000, seed=0, gestures=GESTURES):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for g, name in enumerate(gestures):
        for _ in range(n_per_gesture):
            X.append(one_take(name, rng))
            y.append(g)
    return np.array(X, dtype=np.float32), np.array(y)


if __name__ == "__main__":
    from pathlib import Path

    from gesture_record import sparkline

    real = np.load(Path(__file__).resolve().parent.parent / "data" / "phone_remote.npz")
    rng = np.random.default_rng(1)
    for g, name in enumerate(GESTURES):
        sim = one_take(name, rng)
        rec = real["X"][np.where(real["y"] == g)[0][0]].astype(float)
        print(name)
        for k, a in enumerate(["ax", "ay", "az", "gx", "gy", "gz"]):
            print(f"  {a} sim  {sparkline(sim[k])}   real {sparkline(rec[k])}")
