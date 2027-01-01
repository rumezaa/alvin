"""Keep net_engine running in simulation and answer gestures over a local socket.

Start it (from the tests folder) and leave it running:
    make chip_server                 listens on localhost:5050

Then any program can ask the chip (see python/gesture_model/chip_client.py):
    send 1 byte     C, the number of channels (must match the chip; 0 = stop the server)
    then C*52 bytes x[c][t] at c*52 + t, signed int8
    get one line    {"gesture": 7, "scores": [...], "cycles": 375}

Starting a simulation takes a couple of seconds, so the demo would feel slow if every
gesture started a new one. Here the simulation starts once, loads the weights once, and
then waits. While it waits, no simulated time passes: the chip sits exactly where it was.
"""

import json
import os
import socket
from pathlib import Path

import cocotb
import numpy as np
import test_net_engine as te
from test_net_engine import load_weights, reset, run, write_input

WEIGHTS = Path(os.environ.get("GESTURE_WEIGHTS",
               Path(__file__).resolve().parent.parent / "python" / "gesture_model" / "gesture_weights_int8.npz"))
PORT = int(os.environ.get("CHIP_PORT", 5050))
L_IN = 52


def recv_exact(conn, n):
    data = b""
    while len(data) < n:
        chunk = conn.recv(n - len(data))
        if not chunk:
            return None
        data += chunk
    return data


@cocotb.test()
async def serve(dut):
    w = np.load(WEIGHTS)
    W1, W2, Wf = (w[k].astype(np.int64) for k in ("W1q", "W2q", "Wfq"))
    s1, s2 = int(w["shift1"]), int(w["shift2"])

    await reset(dut)
    c_in = te.C_IN
    assert W1.shape[1] == c_in, f"weights take {W1.shape[1]} channels, the chip {c_in}"
    await load_weights(dut, W1, W2, Wf)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", PORT))
    server.listen(1)
    dut._log.info(f"chip ready on localhost:{PORT}, {c_in} channels (weights from {WEIGHTS.name})")

    served = 0
    while True:
        conn, _ = server.accept()
        with conn:
            while True:
                head = recv_exact(conn, 1)
                if head is None:
                    break  # the client hung up; wait for the next one
                if head[0] == 0:
                    server.close()
                    dut._log.info(f"stopping after {served} gestures")
                    return
                if head[0] != c_in:
                    conn.sendall((json.dumps({"error": f"chip takes {c_in} channels, got {head[0]}"}) + "\n").encode())
                    break
                data = recv_exact(conn, c_in * L_IN)
                if data is None:
                    break
                x = np.frombuffer(data, dtype=np.int8).astype(np.int64).reshape(c_in, L_IN)
                await write_input(dut, x)
                cycles, gesture, scores = await run(dut, s1, s2)
                reply = {"gesture": gesture, "scores": [int(s) for s in scores], "cycles": cycles}
                conn.sendall((json.dumps(reply) + "\n").encode())
                served += 1
