"""PC <-> telefon TCP protokolü (bkz. docs/PROTOCOL.md).

Her mesaj: 1 bayt tip + 4 bayt (big-endian) uzunluk + yük.
"""
from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass

import numpy as np

from .constants import OBS_C

# Telefon -> PC
MSG_INFO = ord("I")
MSG_FRAME = ord("F")
MSG_LOG = ord("L")
MSG_ACK = ord("K")
# PC -> telefon
MSG_ACTION = ord("A")
MSG_TAP = ord("T")
MSG_CONFIG = ord("C")
MSG_MODEL = ord("M")
MSG_PING = ord("P")

_HDR = struct.Struct(">BI")
_FRAME_HDR = struct.Struct(">qqiHH")  # mono_ns, wall_ms, idx, w, h


@dataclass
class Frame:
    image: np.ndarray      # (H, W, 3) uint8 RGB
    mono_ns: int           # telefon System.nanoTime() (CLOCK_MONOTONIC)
    wall_ms: int           # telefon System.currentTimeMillis()
    idx: int               # telefonun kare sayacı
    host_ns: int = 0       # PC'ye varış anı (time.monotonic_ns), gecikme ölçümü için


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("bağlantı kapandı")
        got += k
    return bytes(buf)


def read_message(sock: socket.socket) -> tuple[int, bytes]:
    t, n = _HDR.unpack(recv_exact(sock, _HDR.size))
    return t, recv_exact(sock, n) if n else b""


def write_message(sock: socket.socket, t: int, payload: bytes = b"") -> None:
    sock.sendall(_HDR.pack(t, len(payload)) + payload)


def parse_frame(payload: bytes) -> Frame:
    mono, wall, idx, w, h = _FRAME_HDR.unpack_from(payload, 0)
    data = np.frombuffer(payload, dtype=np.uint8, offset=_FRAME_HDR.size)
    if data.size != w * h * OBS_C:
        raise ValueError(f"kare boyutu uyuşmuyor: {data.size} != {w}x{h}x3")
    return Frame(data.reshape(h, w, OBS_C), mono, wall, idx)


def encode_frame(img: np.ndarray, mono_ns: int, wall_ms: int, idx: int) -> bytes:
    h, w, _ = img.shape
    return _FRAME_HDR.pack(mono_ns, wall_ms, idx, w, h) + np.ascontiguousarray(img, np.uint8).tobytes()


def encode_action(a: int) -> bytes:
    return struct.pack(">B", a)


def encode_tap(x: float, y: float) -> bytes:
    return struct.pack(">ff", x, y)


def encode_model(name: str, data: bytes) -> bytes:
    nb = name.encode()
    return struct.pack(">H", len(nb)) + nb + data


def encode_json(obj) -> bytes:
    return json.dumps(obj).encode()
