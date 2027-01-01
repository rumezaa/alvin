"""The live demo: gesture with the phone -> the chip (in simulation) -> the laptop's volume.

    python gesture_live.py                     phone at 10.0.0.54, volume actions
    python gesture_live.py --phone 10.0.0.54 --dry      print only, change nothing
    python gesture_live.py --replay            no phone: replays your recorded takes (dry)

The chip server (make chip_server PHONE=1) is started automatically if it isn't running.

How a gesture is found in the stream:
  1. phyphox keeps running; every 0.1 s we fetch only the new samples
  2. armed + rotation faster than TRIGGER_DPS -> a gesture has started at time t
  3. once the phone has sent up to t - PRE + 3.12 s, cut that 3.12 s window (PRE = 0.4 s of
     stillness before the motion, like in your recordings), prepare it and send it to the chip
  4. the chip answers with 8 scores; act only if best - second best >= --margin
  5. re-arm after the phone has been still (rotation < QUIET_DPS) for QUIET_S
"""

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

import gesture_actions
from chip_client import Chip
from gesture_data import GESTURES
from gesture_phone_train import prepare, to_int8
from gesture_record import EARTH_G, GYRO_LSB, ONE_G, RATE, SAMPLES

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent / "tests"
WEIGHTS = HERE / "gesture_weights_phone_int8.npz"

WINDOW = SAMPLES / RATE      # 3.12 s
PRE = 0.4                    # seconds kept before the motion starts
TRIGGER_DPS = 60             # rotation speed that counts as "a gesture started"
QUIET_DPS = 30               # below this the phone counts as still
QUIET_S = 0.3                # still for this long -> armed again
KEEP_S = 10                  # seconds of history kept
DPS = GYRO_LSB * np.pi / 180  # recorder units per degree/s (32.8)


class PhoneStream:
    """phyphox remote access, asking only for samples newer than the last one we have."""

    SENSORS = (("acc", ONE_G / EARTH_G), ("gyr", GYRO_LSB))

    def __init__(self, address):
        self.url = ("" if address.startswith("http") else "http://") + address.rstrip("/")
        try:
            names = {b["name"] for b in self._json("/config")["buffers"]}
        except OSError as e:
            sys.exit(f"Can't reach the phone at {self.url} ({e}). phyphox open, remote access on, same WiFi?")
        if not {"gyrX", "gyr_time"} <= names:
            sys.exit('Open the "alvin gestures" experiment in phyphox (it has the gyroscope).')
        self._json("/control?cmd=clear")
        self._json("/control?cmd=start")
        self.last = {"acc": -1.0, "gyr": -1.0}

    def _json(self, path):
        with urllib.request.urlopen(self.url + path, timeout=3) as r:
            return json.loads(r.read())

    def poll(self):
        """New samples: {"acc": (t, (n, 3)), "gyr": (t, (n, 3))} in recorder units."""
        parts = []
        for s, _ in self.SENSORS:
            T = self.last[s]
            parts += [f"{s}_time={T}"] + [f"{s}{k}={T}|{s}_time" for k in "XYZ"]
        b = self._json("/get?" + "&".join(parts))["buffer"]
        out = {}
        for s, scale in self.SENSORS:
            t = np.array(b[f"{s}_time"]["buffer"], dtype=float)
            v = np.stack([np.array(b[s + k]["buffer"], dtype=float) for k in "XYZ"], axis=1) * scale
            n = min(len(t), len(v))
            keep = t[:n] > self.last[s]  # in case the phone sent old samples again
            t, v = t[:n][keep], v[:n][keep]
            if len(t):
                self.last[s] = t[-1]
            out[s] = (t, v)
        return out

    def close(self):
        try:
            self._json("/control?cmd=stop")
        except OSError:
            pass


class ReplayStream:
    """Your recorded takes played back as one long stream, with still gaps in between."""

    def __init__(self, path, seed=0):
        d = np.load(path)
        order = np.random.default_rng(seed).permutation(len(d["y"]))
        rng = np.random.default_rng(seed + 1)
        chunks = []
        for i in order:
            x = d["X"][i].astype(float)  # (6, 312)
            still = x[:, :1] + rng.normal(0, 30, (6, 150))  # 1.5 s holding still
            chunks += [still, x]
        chunks.append(x[:, -1:] + rng.normal(0, 30, (6, 400)))
        self.x = np.concatenate(chunks, axis=1)
        self.labels = [GESTURES[d["y"][i]] for i in order]
        self.pos = 0

    def poll(self):
        n = 10  # 0.1 s
        if self.pos >= self.x.shape[1]:
            raise StopIteration
        t = (self.pos + np.arange(n)) / RATE
        v = self.x[:, self.pos : self.pos + n].T
        t = t[: len(v)]
        self.pos += n
        return {"acc": (t, v[:, :3]), "gyr": (t, v[:, 3:])}

    def close(self):
        pass


def server_up(port=5050):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        return True
    except OSError:
        return False


def start_server():
    """Start make chip_server PHONE=1 in the background and wait until it listens."""
    log = open(TESTS / "sim_build" / "chip_server.log", "w")
    proc = subprocess.Popen(["make", "chip_server", "PHONE=1"], cwd=TESTS, stdout=log, stderr=log)
    print("starting the chip (make chip_server PHONE=1)...", end="", flush=True)
    for _ in range(180):
        if server_up():
            print(" ready")
            return proc
        if proc.poll() is not None:
            sys.exit(f"\nthe chip server stopped, see {log.name}")
        time.sleep(0.5)
        print(".", end="", flush=True)
    sys.exit(f"\nthe chip server didn't start, see {log.name}")


def window(hist, t0):
    """312 samples from time t0 on a 100-per-second grid, (6, 312) like the recorder saves."""
    grid = t0 + np.arange(SAMPLES) / RATE
    rows = []
    for s in ("acc", "gyr"):
        t, v = hist[s]
        rows += [np.interp(grid, t, v[:, k]) for k in range(3)]
    return np.clip(np.round(rows), -32767, 32767)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone", default="10.0.0.54")
    ap.add_argument("--replay", action="store_true", help="play back python/data/phone_remote.npz")
    ap.add_argument("--dry", action="store_true", help="don't change the volume")
    ap.add_argument("--margin", type=int, default=500, help="best score minus second best needed")
    args = ap.parse_args()
    dry = args.dry or args.replay

    w = np.load(WEIGHTS)
    s_in = int(w["s_in"])
    started = None if server_up() else start_server()
    chip = Chip()
    stream = ReplayStream(HERE.parent / "data" / "phone_remote.npz") if args.replay else PhoneStream(args.phone)

    print("\n  gesture     action")
    for g in GESTURES:
        print(f"  {g:11} {gesture_actions.describe(g, 'volume')}")
    print(f"\nready{' (dry run)' if dry else ''}: make a gesture, hold still in between. Ctrl+C to stop.\n")

    hist = {"acc": (np.zeros(0), np.zeros((0, 3))), "gyr": (np.zeros(0), np.zeros((0, 3)))}
    armed, onset, still_since, results = False, None, None, []
    try:
        while True:
            try:
                new = stream.poll()
            except StopIteration:
                break
            except OSError as e:
                print(f"  (phone didn't answer: {e}; is phyphox still open?)")
                time.sleep(1)
                continue
            for s in hist:
                t = np.concatenate([hist[s][0], new[s][0]])
                v = np.concatenate([hist[s][1], new[s][1]])
                if len(t):
                    keep = t > t[-1] - KEEP_S
                    t, v = t[keep], v[keep]
                hist[s] = (t, v)
            gt, gv = new["gyr"]
            speed = np.sqrt((gv**2).sum(axis=1)) / DPS  # degrees/s

            if onset is None:
                for ti, sp in zip(gt, speed):
                    if sp < QUIET_DPS:
                        still_since = ti if still_since is None else still_since
                        if not armed and ti - still_since >= QUIET_S:
                            armed = True
                    else:
                        still_since = None
                    if armed and sp > TRIGGER_DPS:
                        onset, armed = ti, False
                        break

            if onset is not None:
                t0 = onset - PRE
                have = min(hist[s][0][-1] for s in hist if len(hist[s][0]))
                if have >= t0 + WINDOW - 1 / RATE:
                    if hist["acc"][0][0] > t0:  # history starts too late (right after launch)
                        onset = None
                        continue
                    x = to_int8(prepare(window(hist, t0)[None]), s_in)[0]
                    r = chip.classify(x)
                    scores = np.array(r["scores"])
                    best, second = np.argsort(scores)[::-1][:2]
                    margin = int(scores[best] - scores[second])
                    name = GESTURES[best]
                    results.append(name)
                    if margin >= args.margin:
                        what = gesture_actions.do(name, "volume", dry)
                        vol = "" if dry else f" (volume now {gesture_actions.current_volume()})"
                        print(f"  {name:11} margin {margin:5}  -> {what}{vol}")
                    else:
                        print(f"  {name:11} margin {margin:5}  not sure (or {GESTURES[second]}), ignored")
                    onset, still_since = None, None
            if not args.replay:
                time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        stream.close()
        if started:
            chip.stop_server()
            started.wait(timeout=10)
        else:
            chip.close()
    if args.replay:
        right = sum(a == b for a, b in zip(stream.labels, results))
        print(f"\nreplay: {len(results)} gestures found of {len(stream.labels)}, {right} in the right order")


if __name__ == "__main__":
    main()
