"""Kotlin BridgeServer'ın davranışını taklit eden sahte telefonla AppDevice testi."""
import json
import socket
import struct
import threading
import time

import numpy as np

from subway_rl import protocol as P
from subway_rl.constants import FRAME_BYTES, OBS_H, OBS_W
from subway_rl.device import AppDevice


def fake_phone(srv, got):
    s, _ = srv.accept()

    def send(t, payload):
        s.sendall(struct.pack(">BI", t, len(payload)) + payload)

    send(P.MSG_INFO, json.dumps({"screen_w": 1080, "screen_h": 2400}).encode())
    stop = threading.Event()

    def frames():
        i = 0
        while not stop.is_set():
            try:
                _frame(i)
            except OSError:
                return
            i += 1
            time.sleep(0.01)

    def _frame(i):
        if True:
            img = np.full((OBS_H, OBS_W, 3), i % 255, np.uint8)
            send(P.MSG_FRAME, struct.pack(">qqiHH", time.monotonic_ns(), int(time.time() * 1000), i, OBS_W, OBS_H)
                 + img.tobytes())
    threading.Thread(target=frames, daemon=True).start()
    try:
        while True:
            hdr = s.recv(5, socket.MSG_WAITALL)
            if len(hdr) < 5:
                break
            t, n = struct.unpack(">BI", hdr)
            payload = s.recv(n, socket.MSG_WAITALL) if n else b""
            got.append((t, payload))
            if t == P.MSG_PING:
                send(P.MSG_ACK, f"ping:{time.monotonic_ns()}".encode())
            if t == P.MSG_MODEL:
                nl = struct.unpack(">H", payload[:2])[0]
                send(P.MSG_ACK, payload[2:2 + nl])
    finally:
        stop.set()


def test_app_device_roundtrip():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    got = []
    threading.Thread(target=fake_phone, args=(srv, got), daemon=True).start()
    dev = AppDevice(port=port, use_adb=False, record_touches=False)
    assert dev.info["screen_w"] == 1080
    f1 = dev.next_frame()
    f2 = dev.next_frame()
    assert f2.idx > f1.idx and f1.image.shape == (OBS_H, OBS_W, 3)
    dev.act(3)
    dev.tap(0.25, 0.75)
    dev.upload("policy.onnx", b"x" * 1000)
    time.sleep(0.1)
    types = [t for t, _ in got]
    assert P.MSG_CONFIG in types and P.MSG_ACTION in types and P.MSG_TAP in types and P.MSG_MODEL in types
    act = [p for t, p in got if t == P.MSG_ACTION][0]
    assert act == bytes([3])
    tap = [p for t, p in got if t == P.MSG_TAP][0]
    assert struct.unpack(">ff", tap) == (0.25, 0.75)
    lat = dev.measure_latency(n=5)
    assert lat["ok"] and 0 <= lat["frame_age_ms_median"] < 200, lat
    dev.close()
