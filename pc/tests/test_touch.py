from subway_rl.constants import DOWN, HOVER, LEFT, RIGHT, UP
from subway_rl.touch import ClockMapper, GeteventParser, SwipeDetector


def _lines(t0, pts, tid=5):
    out = []
    t = t0
    out.append(f"[{t:14.6f}] EV_ABS       ABS_MT_TRACKING_ID   {tid:08x}")
    for i, (x, y) in enumerate(pts):
        out.append(f"[{t:14.6f}] EV_ABS       ABS_MT_POSITION_X    {x:08x}")
        out.append(f"[{t:14.6f}] EV_ABS       ABS_MT_POSITION_Y    {y:08x}")
        if i == 0:
            out.append(f"[{t:14.6f}] EV_KEY       BTN_TOUCH            DOWN")
        out.append(f"[{t:14.6f}] EV_SYN       SYN_REPORT           00000000")
        t += 0.008
    out.append(f"[{t:14.6f}] EV_ABS       ABS_MT_TRACKING_ID   ffffffff")
    out.append(f"[{t:14.6f}] EV_KEY       BTN_TOUCH            UP")
    out.append(f"[{t:14.6f}] EV_SYN       SYN_REPORT           00000000")
    return out


def _run(lines):
    det = SwipeDetector(1080, 2400)
    p = GeteventParser(det, 1079, 2399, 1080, 2400)
    for l in lines:
        p.feed(l + "\r\n")
    return [e.action for e in det.pop()]


def test_swipes():
    assert _run(_lines(100.0, [(500, 1200), (450, 1200), (380, 1205), (300, 1210)])) == [LEFT]
    assert _run(_lines(100.0, [(500, 1200), (560, 1200), (640, 1195)])) == [RIGHT]
    assert _run(_lines(100.0, [(500, 1200), (505, 1150), (508, 1080)])) == [UP]
    assert _run(_lines(100.0, [(500, 1200), (502, 1260), (503, 1330)])) == [DOWN]


def test_tap_and_double_tap():
    assert _run(_lines(100.0, [(500, 1200), (501, 1201)])) == []
    two = _lines(100.0, [(500, 1200), (501, 1201)]) + _lines(100.15, [(500, 1200), (501, 1201)], tid=6)
    assert _run(two) == [HOVER]


def test_device_path_prefix_format():
    l = "[   56107.218753] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000001"
    det = SwipeDetector(1080, 2400)
    p = GeteventParser(det, 1079, 2399, 1080, 2400)
    p.feed(l)
    assert p.pending_down


def test_clock_mapper():
    c = ClockMapper()
    c.update(mono_ns=5_000_000_000_000, wall_ms=1_700_000_000_000)
    assert c.to_mono(5_000_100_000_000) == 5_000_100_000_000 and c.mode == "mono"
    c2 = ClockMapper()
    c2.update(mono_ns=5_000_000_000_000, wall_ms=1_700_000_000_000)
    m = c2.to_mono(1_700_000_000_050 * 1_000_000)
    assert c2.mode == "wall" and abs(m - (5_000_000_000_000 + 50_000_000)) < 10
