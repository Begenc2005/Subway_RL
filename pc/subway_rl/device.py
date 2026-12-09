"""Cihaz soyutlaması: gerçek telefon (AppDevice) veya simülatör (sim.SimDevice).

Ortak arayüz:
    next_frame(timeout) -> Frame        yeni bir kare bekler
    act(action)                         swipe / çift dokunma
    tap(x, y)                           normalize (0..1) koordinatta dokunma
    human_actions() -> [(mono_ns, a)]   insanın son yaptığı swipe'lar
    upload(name, data)                  telefona model dosyası gönder
    close()
"""
from __future__ import annotations

import json
import socket
import threading
import time

from . import protocol as P
from .constants import CONTROL_HZ, DEFAULT_PORT


class Device:
    info: dict = {}

    def next_frame(self, timeout: float = 2.0) -> P.Frame:  # pragma: no cover
        raise NotImplementedError

    def act(self, action: int) -> None:  # pragma: no cover
        raise NotImplementedError

    def tap(self, x: float, y: float) -> None:  # pragma: no cover
        raise NotImplementedError

    def human_actions(self) -> list[tuple[int, int]]:
        return []

    def upload(self, name: str, data: bytes) -> None:  # pragma: no cover
        raise NotImplementedError

    def configure(self, cfg: dict) -> None:
        pass

    def close(self) -> None:
        pass

    @property
    def realtime(self) -> bool:
        return True


class AppDevice(Device):
    """Telefondaki SubwayRL uygulamasının 'Öğrenme modu'na bağlanır."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, serial: str | None = None,
                 use_adb: bool = True, record_touches: bool = True, fps: int = CONTROL_HZ):
        self.serial = serial
        if use_adb:
            from . import adb
            adb.forward(port, serial)
        self.sock = socket.create_connection((host, port), timeout=10)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(None)
        self.send_lock = threading.Lock()
        self.cv = threading.Condition()
        self.latest: P.Frame | None = None
        self.returned_idx = -1
        self.acks: list[str] = []
        self.logs: list[str] = []
        self.closed = False
        self.info = {}
        self.th = threading.Thread(target=self._recv_loop, daemon=True)
        self.th.start()
        t0 = time.time()
        while not self.info and time.time() - t0 < 5:
            time.sleep(0.02)
        if not self.info:
            raise ConnectionError("Telefondan INFO mesajı gelmedi. Uygulamada 'Öğrenme modu' açık mı?")
        self.configure({"fps": fps})

        from .touch import ClockMapper
        self.clock = ClockMapper()
        self.reader = None
        if record_touches and use_adb:
            from . import adb
            from .touch import GeteventParser, GeteventReader, SwipeDetector
            sw, sh = self.info.get("screen_w"), self.info.get("screen_h")
            if not sw:
                sw, sh = adb.screen_size(serial)
            td = adb.find_touch_device(serial)
            parser = GeteventParser(SwipeDetector(sw, sh), td.max_x, td.max_y, sw, sh)
            self.reader = GeteventReader(serial, td.path, parser)
            self._unmapped: list = []

    # -- alma döngüsü --------------------------------------------------------
    def _recv_loop(self):
        try:
            while True:
                t, payload = P.read_message(self.sock)
                if t == P.MSG_FRAME:
                    fr = P.parse_frame(payload)
                    with self.cv:
                        self.latest = fr
                        self.cv.notify_all()
                elif t == P.MSG_INFO:
                    self.info = json.loads(payload.decode())
                elif t == P.MSG_ACK:
                    self.acks.append(payload.decode())
                elif t == P.MSG_LOG:
                    msg = payload.decode(errors="replace")
                    self.logs.append(msg)
                    print("[telefon]", msg)
        except Exception as e:  # bağlantı koptu
            if not self.closed:
                print("[device] bağlantı kesildi:", e)
        finally:
            self.closed = True
            with self.cv:
                self.cv.notify_all()

    # -- arayüz --------------------------------------------------------------
    def next_frame(self, timeout: float = 2.0) -> P.Frame:
        deadline = time.time() + timeout
        with self.cv:
            while (self.latest is None or self.latest.idx == self.returned_idx) and not self.closed:
                rem = deadline - time.time()
                if rem <= 0:
                    raise TimeoutError("telefondan kare gelmiyor")
                self.cv.wait(rem)
            if self.closed:
                raise ConnectionError("bağlantı kapalı")
            fr = self.latest
            self.returned_idx = fr.idx
        self.clock.update(fr.mono_ns, fr.wall_ms)
        return fr

    def _send(self, t: int, payload: bytes = b""):
        with self.send_lock:
            P.write_message(self.sock, t, payload)

    def act(self, action: int) -> None:
        self._send(P.MSG_ACTION, P.encode_action(action))

    def tap(self, x: float, y: float) -> None:
        self._send(P.MSG_TAP, P.encode_tap(x, y))

    def configure(self, cfg: dict) -> None:
        self._send(P.MSG_CONFIG, P.encode_json(cfg))

    def upload(self, name: str, data: bytes, timeout: float = 30) -> None:
        self.acks.clear()
        self._send(P.MSG_MODEL, P.encode_model(name, data))
        t0 = time.time()
        while name not in self.acks:
            if time.time() - t0 > timeout or self.closed:
                raise TimeoutError(f"{name} yüklemesi onaylanmadı")
            time.sleep(0.05)

    def human_actions(self) -> list[tuple[int, int]]:
        if not self.reader:
            return []
        out = []
        pend = self._unmapped + self.reader.pop()
        self._unmapped = []
        for ev in pend:
            m = self.clock.to_mono(ev.t_ns, ev.host_t)
            if m is None:
                self._unmapped.append(ev)
            else:
                out.append((m, ev.action))
        return out

    def close(self) -> None:
        self.closed = True
        if self.reader:
            self.reader.close()
        try:
            self.sock.close()
        except Exception:
            pass


def open_device(kind: str = "phone", **kw) -> Device:
    if kind == "sim":
        from .sim import SimDevice
        return SimDevice(**kw)
    return AppDevice(**kw)
