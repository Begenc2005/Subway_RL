"""ADB yardımcıları: port yönlendirme, ekran bilgisi, dokunmatik cihazı bulma."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass


class AdbError(RuntimeError):
    pass


def adb_path() -> str:
    p = shutil.which("adb")
    if not p:
        raise AdbError("adb bulunamadı. Android platform-tools kurun ve PATH'e ekleyin.")
    return p


def adb(*args: str, serial: str | None = None, timeout: float = 15) -> str:
    cmd = [adb_path()]
    if serial:
        cmd += ["-s", serial]
    cmd += list(args)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise AdbError(f"{' '.join(cmd)} başarısız: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def devices() -> list[str]:
    out = adb("devices")
    return [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]


def forward(port: int, serial: str | None = None) -> None:
    adb("forward", f"tcp:{port}", f"tcp:{port}", serial=serial)


def screen_size(serial: str | None = None) -> tuple[int, int]:
    out = adb("shell", "wm", "size", serial=serial)
    m = re.findall(r"(\d+)x(\d+)", out)
    if not m:
        raise AdbError(f"ekran boyutu okunamadı: {out}")
    w, h = map(int, m[-1])  # override varsa sonuncusu geçerlidir
    return w, h


@dataclass
class TouchDevice:
    path: str
    max_x: int
    max_y: int
    name: str = ""


def find_touch_device(serial: str | None = None) -> TouchDevice:
    """`getevent -lp` çıktısından ABS_MT_POSITION_X/Y olan cihazı bulur."""
    out = adb("shell", "getevent", "-lp", serial=serial, timeout=20)
    best: TouchDevice | None = None
    cur_path, cur_name, mx, my = None, "", None, None

    def flush():
        nonlocal best
        if cur_path and mx and my:
            cand = TouchDevice(cur_path, mx, my, cur_name)
            # Adında touch geçen cihazı tercih et
            if best is None or ("touch" in cur_name.lower() and "touch" not in best.name.lower()):
                best = cand

    for line in out.splitlines():
        m = re.match(r"add device \d+: (\S+)", line)
        if m:
            flush()
            cur_path, cur_name, mx, my = m.group(1), "", None, None
            continue
        m = re.search(r'name:\s+"(.*)"', line)
        if m:
            cur_name = m.group(1)
        m = re.search(r"ABS_MT_POSITION_X\s*:.*max (\d+)", line)
        if m:
            mx = int(m.group(1))
        m = re.search(r"ABS_MT_POSITION_Y\s*:.*max (\d+)", line)
        if m:
            my = int(m.group(1))
    flush()
    if best is None:
        raise AdbError("Dokunmatik ekran giriş cihazı bulunamadı (getevent -lp).")
    return best
