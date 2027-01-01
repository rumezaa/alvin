"""Talk to the chip server (tests/serve_net.py, started with `make chip_server`).

    from chip_client import Chip
    chip = Chip()
    answer = chip.classify(x)     # x: (C, 52) int8 values, C = the chip's channels (3 or 6)
    answer["gesture"], answer["scores"], answer["cycles"]

Run this file to check the server against the golden model on a few test gestures:
    python chip_client.py
"""

import json
import socket

import numpy as np

PORT = 5050


class Chip:
    def __init__(self, port=PORT):
        self.sock = socket.create_connection(("127.0.0.1", port))
        self.reader = self.sock.makefile("r")

    def classify(self, x):
        x = np.asarray(x)
        assert x.ndim == 2 and x.shape[1] == 52, f"expected (channels, 52), got {x.shape}"
        assert x.min() >= -128 and x.max() <= 127, "values must fit in int8"
        self.sock.sendall(bytes([x.shape[0]]) + x.astype(np.int8).tobytes())
        answer = json.loads(self.reader.readline())
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def stop_server(self):
        self.sock.sendall(bytes([0]))
        self.sock.close()

    def close(self):
        self.sock.close()


if __name__ == "__main__":
    import time
    from pathlib import Path

    from gesture_data import GESTURES, load
    from gesture_quantize import golden_forward, quantize_inputs

    w = np.load(Path(__file__).resolve().parent / "gesture_weights_int8.npz")
    W1, W2, Wf = (w[k].astype(np.int64) for k in ("W1q", "W2q", "Wfq"))
    d = load()
    X = quantize_inputs(d["X_test"][:10])

    chip = Chip()
    for i, x in enumerate(X):
        t0 = time.perf_counter()
        a = chip.classify(x)
        ms = (time.perf_counter() - t0) * 1000
        golden = golden_forward(x, W1, W2, Wf, int(w["shift1"]), int(w["shift2"]))
        ok = a["scores"] == [int(s) for s in golden]
        print(f"{i}: chip says {GESTURES[a['gesture']]:10}  true {GESTURES[d['y_test'][i]]:10}  "
              f"{'= golden' if ok else 'DIFFERENT FROM GOLDEN'}  {ms:.0f} ms")
    chip.close()
