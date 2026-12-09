"""Simülatör uzmanının (gösterim kaynağı) öğrenilebilir ve tutarlı davrandığını doğrular."""
from subway_rl.constants import DOWN, LEFT, NOOP, RIGHT, UP
from subway_rl.sim import SimDevice
from subway_rl.touch import ClockMapper

OPPOSITE = {(UP, DOWN), (DOWN, UP), (LEFT, RIGHT), (RIGHT, LEFT)}


def test_expert_no_jitter_and_survives():
    dev = SimDevice(seed=3, human="expert", skill=1.0, auto_restart=True)
    last = (-99, NOOP)
    reversals = n_act = 0
    for k in range(1200):
        dev.next_frame()
        for _, a in dev.human_actions():
            n_act += 1
            if k - last[0] <= 1 and (last[1], a) in OPPOSITE:
                reversals += 1
            last = (k, a)
    # eski uzman tehlikede her tık YUKARI/AŞAĞI arasında gidip geliyordu (eylemlerin ~%30'u)
    assert reversals <= max(1, n_act // 30)
    assert n_act > 20
    assert dev.sim.runs <= 2  # 1 dakikada en fazla bir ölüm (uzman ort. ~2 dk hayatta kalır)


def test_clock_mapper_unknown_clock_estimates_offset():
    c = ClockMapper()
    c.update(5_000_000_000_000, 1_700_000_000_000)  # mono=5000 sn, wall=epoch ms
    boot = 5_000_000_000_000 + 3_600 * 10**9  # BOOTTIME: 1 saat ileride
    m = c.to_mono(boot + 10_000_000, arrival_host_t=c.host_t)
    assert c.mode == "est"
    assert abs(m - (5_000_000_000_000)) < 50_000_000
