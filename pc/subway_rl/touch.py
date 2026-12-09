"""İnsan dokunuşlarını `adb shell getevent` ile okuyup swipe eylemlerine çevirir.

Kullanıcı oyunu telefonda NORMAL şekilde oynar; bu modül dokunmatik ekranın ham
olaylarını okur ve oyunun algıladığı gibi (hareket eşiği aşıldığı anda) swipe
yönünü belirler. Root gerekmez.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass

from .constants import DOWN, HOVER, LEFT, RIGHT, UP

LINE_RE = re.compile(r"\[\s*(\d+)\.(\d+)\]\s+(?:(\S+):\s+)?(\S+)\s+(\S+)\s+(\S+)")


@dataclass
class HumanAction:
    t_ns: int        # getevent zaman damgası (ns), saat türü sonradan eşlenir
    action: int
    host_t: float | None = None  # PC'ye varış anı (time.monotonic), saat kestirimi için


class SwipeDetector:
    """Ham dokunma noktalarından swipe/çift dokunma çıkarır.

    Koordinatlar piksel cinsindendir (izotropik eşik için).
    """

    def __init__(self, screen_w: int, screen_h: int, thresh_frac: float = 0.045,
                 tap_max_ms: float = 220, double_tap_ms: float = 320):
        self.thr = thresh_frac * screen_w
        self.tap_max_ns = int(tap_max_ms * 1e6)
        self.dt_ns = int(double_tap_ms * 1e6)
        self.down = False
        self.origin = None
        self.start_ns = 0
        self.moved = False
        self.last_tap_ns = -10**18
        self.out: list[HumanAction] = []

    def touch_down(self, t_ns: int, x: float, y: float):
        self.down, self.origin, self.start_ns, self.moved = True, (x, y), t_ns, False

    def touch_move(self, t_ns: int, x: float, y: float):
        if not self.down:
            self.touch_down(t_ns, x, y)
            return
        if self.origin is None or self.moved:
            if self.origin is None:
                self.origin = (x, y)
            return  # oyun her dokunuşta tek swipe algılar
        dx, dy = x - self.origin[0], y - self.origin[1]
        if max(abs(dx), abs(dy)) >= self.thr:
            if abs(dx) >= abs(dy):
                a = RIGHT if dx > 0 else LEFT
            else:
                a = DOWN if dy > 0 else UP
            self.out.append(HumanAction(t_ns, a))
            self.moved = True

    def touch_up(self, t_ns: int):
        if self.down and not self.moved and t_ns - self.start_ns <= self.tap_max_ns:
            if self.start_ns - self.last_tap_ns <= self.dt_ns:
                self.out.append(HumanAction(self.start_ns, HOVER))
                self.last_tap_ns = -10**18
            else:
                self.last_tap_ns = self.start_ns
        self.down, self.origin = False, None

    def pop(self) -> list[HumanAction]:
        o, self.out = self.out, []
        return o


class GeteventParser:
    """getevent -lt satırlarını SwipeDetector olaylarına çevirir (tek parmak / slot 0)."""

    def __init__(self, det: SwipeDetector, max_x: int, max_y: int, screen_w: int, screen_h: int):
        self.det = det
        self.sx = screen_w / max(1, max_x + 1)
        self.sy = screen_h / max(1, max_y + 1)
        self.slot = 0
        self.x = self.y = None
        self.pending_down = False
        self.pending_up = False
        self.pos_changed = False

    def feed(self, line: str):
        m = LINE_RE.match(line.strip())
        if not m:
            return
        sec, frac, _dev, typ, code, val = m.groups()
        t_ns = int(sec) * 1_000_000_000 + int(frac.ljust(9, "0")[:9])
        if typ == "EV_ABS":
            if code == "ABS_MT_SLOT":
                self.slot = int(val, 16)
            elif self.slot != 0:
                return
            elif code == "ABS_MT_TRACKING_ID":
                if val.lower() == "ffffffff":
                    self.pending_up = True
                else:
                    self.pending_down = True
            elif code == "ABS_MT_POSITION_X":
                self.x = int(val, 16) * self.sx
                self.pos_changed = True
            elif code == "ABS_MT_POSITION_Y":
                self.y = int(val, 16) * self.sy
                self.pos_changed = True
        elif typ == "EV_KEY" and code == "BTN_TOUCH":
            if val == "DOWN":
                self.pending_down = True
            elif val == "UP":
                self.pending_up = True
        elif typ == "EV_SYN" and code == "SYN_REPORT":
            if self.pending_down and self.x is not None and self.y is not None:
                self.det.touch_down(t_ns, self.x, self.y)
            elif self.pos_changed and self.x is not None and self.y is not None:
                self.det.touch_move(t_ns, self.x, self.y)
            if self.pending_up:
                self.det.touch_up(t_ns)
            self.pending_down = self.pending_up = self.pos_changed = False


class GeteventReader:
    """Arka planda `adb shell getevent -lt <cihaz>` çalıştırır."""

    def __init__(self, serial: str | None, touch_path: str, parser: GeteventParser):
        from .adb import adb_path
        cmd = [adb_path()] + (["-s", serial] if serial else []) + \
              ["shell", "-t", "-t", "getevent", "-lt", touch_path]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.parser = parser
        self.lock = threading.Lock()
        self.events: deque[HumanAction] = deque()
        self.alive = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        assert self.proc.stdout
        for line in self.proc.stdout:
            with self.lock:
                self.parser.feed(line)
                now = time.monotonic()
                for ev in self.parser.det.pop():
                    ev.host_t = now
                    self.events.append(ev)
        self.alive = False

    def pop(self) -> list[HumanAction]:
        with self.lock:
            out = list(self.events)
            self.events.clear()
        return out

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(2)
        except Exception:
            self.proc.kill()


class ClockMapper:
    """getevent zamanını telefonun System.nanoTime() saatine eşler.

    Linux evdev varsayılan olarak CLOCK_REALTIME kullanır, bazı cihazlar
    CLOCK_MONOTONIC kullanır. Hangisi olduğu ilk olayda otomatik bulunur.
    """

    def __init__(self):
        self.mode: str | None = None
        self.mono_ns = None
        self.wall_ms = None
        self.host_t = None

    def update(self, mono_ns: int, wall_ms: int):
        self.mono_ns, self.wall_ms, self.host_t = mono_ns, wall_ms, time.monotonic()

    def to_mono(self, t_ns: int, arrival_host_t: float | None = None) -> int | None:
        if self.mono_ns is None:
            return None
        if self.mode is None:
            dm = abs(t_ns - self.mono_ns)
            dw = abs(t_ns - self.wall_ms * 1_000_000)
            if min(dm, dw) <= 20e9:
                self.mode = "mono" if dm < dw else "wall"
            else:
                # Ne MONOTONIC ne REALTIME (ör. CLOCK_BOOTTIME: derin uykudan sonra MONOTONIC'ten
                # saatlerce ileride). Eskiden bu durumda olaylar sessizce hiç eşlenmiyor ve TÜM
                # swipe'lar kayboluyordu. Şimdi sabit fark, olayın PC'ye varış anından kestirilir
                # (doğruluk ~adb gecikmesi, birkaç on ms) ve kullanıcı uyarılır.
                host = arrival_host_t if arrival_host_t is not None else time.monotonic()
                phone_now = self.mono_ns + int((host - self.host_t) * 1e9)
                self.est_offset = t_ns - phone_now
                self.mode = "est"
                print(f"[uyarı] getevent saati MONOTONIC/REALTIME değil; fark kestirildi "
                      f"({self.est_offset / 1e9:.1f} sn). Etiket zamanlaması ±30 ms sapabilir.")
        if self.mode == "mono":
            return t_ns
        if self.mode == "est":
            return t_ns - self.est_offset
        return t_ns - (self.wall_ms * 1_000_000 - self.mono_ns)
