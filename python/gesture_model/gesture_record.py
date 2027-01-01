"""Record your own gestures, from your phone (phyphox) or the MPU-6050.

    python gesture_record.py --phone 10.0.0.54     phone: phyphox "alvin gestures"
                                                   (accelerometer + gyroscope, load
                                                   alvin_gestures.phyphox once) or
                                                   "Acceleration with g" (accelerometer
                                                   only), remote access on, same WiFi
    python gesture_record.py                       MPU-6050 on the Uno (arduino/mpu_stream)
    python gesture_record.py --per 10              fewer of each (default 30)
    python gesture_record.py --phone 10.0.0.54 --out phone_remote --per 3
                                                   save to python/data/phone_remote.npz
    --grip remote (default with the phone): screen up, top of the phone pointing at the
    laptop, like a TV remote. --grip upright: screen facing you, like a selfie.

With the phone, keep phyphox open on the experiment with the screen on. The
recorder starts and stops the measurement itself, so you don't press anything in the app.
With the Uno, close the Arduino Serial Monitor first (only one program can use the port).

Each take: the gesture's name, a 3-2-1 countdown, then exactly 312 samples (3.12 s at 100
samples per second). Start moving at GO and finish before the bar is full. Then:
    Enter  keep it
    r      record it again
    q      quit (everything kept so far is already saved)

The gestures come in a shuffled order, so you don't do 30 circles in a row and get lazy
on the last ones. Hold the sensor the same way every time (labels up, pins toward your
wrist): the net learns directions in the sensor's own axes.

Saved after every kept take, phone to python/data/phone_gestures.npz and the MPU-6050 to
python/data/my_gestures.npz (separate files: different sensors, different axes):
    X  (N, C, 312) int16  C = 6: acceleration x/y/z (8192 = 1 g) then rotation x/y/z
                          (32.8 = 1 degree/s, the MPU-6050's +-1000 degrees/s range);
                          C = 3: acceleration only. Phone readings are converted to these units.
    y  (N,)        int    label, 0..7 in GESTURES order
"""

import argparse
import glob
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import serial

from gesture_data import GESTURES

RATE = 100          # samples per second (set by mpu_stream.ino)
SAMPLES = 312       # 3.12 s; averaging blocks of 6 later gives the chip's 52 steps
ONE_G = 8192        # +-4 g range
DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "my_gestures.npz"
EARTH_G = 9.81      # m/s^2, phyphox reports acceleration in m/s^2
GYRO_LSB = 32.8 * 180 / np.pi   # per rad/s: 32.8 per degree/s (+-1000 degrees/s range)

GRIPS = {
    "remote":  "Hold it like a TV remote: screen up, top of the phone pointing at the laptop",
    "upright": "Hold it upright, screen facing you, like taking a selfie",
}
GRIP = "sensor"

HINTS = {
    "zigzag":     "a zigzag going down, 3 or 4 turns, like a lightning bolt",
    "square":     "a square, start top-left, go clockwise",
    "line_left":  "one straight move to the left",
    "line_right": "one straight move to the right",
    "line_up":    "one straight move up",
    "line_down":  "one straight move down",
    "circle_ccw": "a circle, counterclockwise",
    "circle_cw":  "a circle, clockwise",
}


# ---------------------------------------------------------------- serial


def find_port():
    ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*"))
    if len(ports) == 1:
        return ports[0]
    if not ports:
        sys.exit("No Arduino found. Is the USB cable plugged in?")
    sys.exit(f"More than one port: {ports}. Pick one with --port.")


def parse(line):
    """b'-120 85 16420\\r\\n' -> (-120, 85, 16420), or None for anything else."""
    parts = line.decode(errors="replace").split()
    if len(parts) != 3:
        return None
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def open_sensor(port):
    try:
        ser = serial.Serial(port, 115200, timeout=1)
    except serial.SerialException as e:
        sys.exit(f"Can't open {port} ({e}). Close the Arduino Serial Monitor and try again.")
    time.sleep(2)  # opening the port restarts the Uno
    ser.reset_input_buffer()
    for _ in range(50):
        if parse(ser.readline()):
            return ser
    sys.exit("The Uno is sending nothing useful. Is mpu_stream uploaded (not mpu_check)?")


def progress(fraction):
    done = int(fraction * 30)
    print(f"\r  [{'#' * done}{'.' * (30 - done)}]", end="", flush=True)


class Phone:
    """phyphox's remote access: a small web server on the phone."""

    def __init__(self, address):
        if not address.startswith("http"):
            address = "http://" + address
        self.url = address.rstrip("/")
        try:
            cfg = self._json("/config")
        except OSError as e:
            sys.exit(f"Can't reach the phone at {self.url} ({e}). Same WiFi? Remote access on?")
        names = {b["name"] for b in cfg.get("buffers", [])}
        if not {"accX", "accY", "accZ", "acc_time"} <= names:
            sys.exit(f'phyphox is on "{cfg.get("localTitle")}". Open "alvin gestures".')
        self.gyro = {"gyrX", "gyrY", "gyrZ", "gyr_time"} <= names
        if not self.gyro:
            print('Note: accelerometer only (3 channels). Open "alvin gestures" for the gyroscope too.')

    def _json(self, path):
        with urllib.request.urlopen(self.url + path, timeout=5) as r:
            return json.loads(r.read())

    def record(self):
        """Exactly SAMPLES readings on a 100-per-second grid. Returns (SAMPLES, 3) int array."""
        self._json("/control?cmd=clear")
        self._json("/control?cmd=start")
        t0 = time.time()
        wait = SAMPLES / RATE + 0.25  # a little extra, so the window is surely covered
        while time.time() - t0 < wait:
            progress(min(1, (time.time() - t0) / wait))
            time.sleep(0.05)
        self._json("/control?cmd=stop")
        print()
        sensors = [("acc", ONE_G / EARTH_G)] + ([("gyr", GYRO_LSB)] if self.gyro else [])
        query = "&".join(f"{s}{k}=full" for s, _ in sensors for k in ("X", "Y", "Z", "_time"))
        b = self._json("/get?" + query)["buffer"]
        times, values = [], []
        for s, scale in sensors:
            t = np.array(b[f"{s}_time"]["buffer"], dtype=float)
            if len(t) < 2 or t[-1] - t[0] < (SAMPLES - 1) / RATE:
                raise RuntimeError(f"the phone sent only {len(t)} {s} samples (screen locked?)")
            times.append(t)
            values.append((t, [np.array(b[s + k]["buffer"], dtype=float) * scale for k in "XYZ"]))
        start = max(t[0] for t in times)  # both sensors have data from here on
        grid = start + np.arange(SAMPLES) / RATE  # exactly 100 per second
        if any(grid[-1] > t[-1] for t in times):
            raise RuntimeError("the sensors stopped early (try again)")
        rec = np.stack([np.interp(grid, t, v) for t, vs in values for v in vs], axis=1)
        return np.clip(np.round(rec), -32767, 32767).astype(np.int64)

    def close(self):
        pass


class Uno:
    def __init__(self, port):
        self.ser = open_sensor(port)

    def record(self):
        return record(self.ser)

    def close(self):
        self.ser.close()


def record(ser):
    """Exactly SAMPLES readings, starting now. Returns (SAMPLES, 3) int array."""
    ser.reset_input_buffer()
    ser.readline()  # the first line after the reset may be cut in half
    rows = []
    while len(rows) < SAMPLES:
        line = ser.readline()
        if not line:
            raise RuntimeError("the Uno stopped sending (USB cable?)")
        r = parse(line)
        if r:
            rows.append(r)
            if len(rows) % 8 == 0:
                progress(len(rows) / SAMPLES)
    print()
    return np.array(rows, dtype=np.int64)


# ---------------------------------------------------------------- checks and preview


def problems(rec):
    """Things that make a take useless for training. rec is (SAMPLES, 3)."""
    out = []
    if (rec == -1).all(axis=1).any():
        out.append("the sensor dropped out (-1 -1 -1): press it back onto the pins")
    if (np.abs(rec[:, :3]) >= 32767).any():
        out.append("hit the 4 g limit somewhere: a little gentler")
    if rec.shape[1] > 3 and (np.abs(rec[:, 3:]) >= 32767).any():
        out.append("turned faster than 1000 degrees/s: a little slower")
    acc = rec[:, :3]
    move = np.linalg.norm(acc - acc.mean(axis=0), axis=1)  # how far from resting, per sample
    if move.max() < 0.15 * ONE_G:
        out.append("barely any movement seen")
    elif move[-15:].max() > 0.5 * move.max():
        out.append("still moving at the very end: finish a bit faster")
    return out


def sparkline(v, width=52):
    """A row of block characters showing the shape of one axis."""
    v = v[: len(v) // width * width].reshape(width, -1).mean(axis=1)
    lo, hi = v.min(), v.max()
    blocks = "▁▂▃▄▅▆▇█"
    if hi - lo < 1e-9:
        return blocks[0] * width
    return "".join(blocks[int((x - lo) / (hi - lo) * 7.999)] for x in v)


# ---------------------------------------------------------------- session


def load_saved():
    if OUT.exists():
        d = np.load(OUT)
        return list(d["X"]), list(d["y"])
    return [], []


def save(X, y):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, X=np.array(X, dtype=np.int16),
             y=np.array(y, dtype=np.int64), rate=RATE, one_g=ONE_G, grip=GRIP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=30, help="takes per gesture")
    ap.add_argument("--port", default=None, help="the Uno's serial port")
    ap.add_argument("--phone", default=None, help="phyphox address, e.g. 10.0.0.54")
    ap.add_argument("--out", default=None,
                    help="file name in python/data (default phone_gestures / my_gestures)")
    ap.add_argument("--grip", default="remote", choices=sorted(GRIPS),
                    help="how you hold the phone (only shown as a reminder and saved)")
    args = ap.parse_args()

    global OUT, GRIP
    if args.phone:
        OUT = DATA / "phone_gestures.npz"
        GRIP = args.grip
    if args.out:
        name = args.out if args.out.endswith(".npz") else args.out + ".npz"
        OUT = DATA / name

    X, y = load_saved()
    counts = [sum(1 for lab in y if lab == g) for g in range(len(GESTURES))]
    todo = [g for g in range(len(GESTURES)) for _ in range(max(0, args.per - counts[g]))]
    random.shuffle(todo)
    if not todo:
        print(f"Already {args.per} of every gesture in {OUT}. Use --per for more.")
        return
    print(f"Saved so far: {len(y)} takes. This session: {len(todo)} to go.")

    if args.phone:
        sensor = Phone(args.phone)
        print(f"Phone OK. {GRIPS[args.grip]}, the same way every take.\n")
    else:
        sensor = Uno(args.port or find_port())
        print("Sensor OK. Hold it labels up, pins toward your wrist.\n")

    i = 0
    while i < len(todo):
        g = todo[i]
        name = GESTURES[g]
        print(f"[{len(y) + 1}]  {name}  ({counts[g] + 1}/{args.per}): {HINTS[name]}")
        input("  press Enter when ready")
        for n in ("3", "2", "1"):
            print(f"  {n}...", end="", flush=True)
            time.sleep(0.6)
        print("  GO")
        try:
            rec = sensor.record()
        except (RuntimeError, OSError) as e:
            print(f"\n  ! {e}. Trying that one again.")
            continue

        if X and len(X[0]) != rec.shape[1]:
            sys.exit(f"{OUT.name} holds {len(X[0])}-channel takes but this sensor gives "
                     f"{rec.shape[1]}. Use a different --out.")
        for axis, v in zip(["ax", "ay", "az", "gx", "gy", "gz"], rec.T):
            print(f"  {axis} {sparkline(v)}")
        for p in problems(rec):
            print(f"  ! {p}")

        answer = input("  Enter = keep, r = redo, q = quit: ").strip().lower()
        if answer == "q":
            break
        if answer == "r":
            continue
        X.append(rec.T)
        y.append(g)
        counts[g] += 1
        save(X, y)
        i += 1
        print()

    sensor.close()
    print(f"\n{len(y)} takes saved to {OUT}")
    print("  " + ", ".join(f"{n} {c}" for n, c in zip(GESTURES, counts)))


if __name__ == "__main__":
    main()
