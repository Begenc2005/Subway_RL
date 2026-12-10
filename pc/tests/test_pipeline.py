"""Simülatörde küçük uçtan uca duman testi: kayıt -> etiket -> BC -> oynatma -> ONNX."""
import numpy as np

from subway_rl.agent import AgentRuntime, make_backend
from subway_rl.dataset import BCDataset, LabelCfg
from subway_rl.runner import play, record_demo
from subway_rl.session import list_sessions
from subway_rl.sim import SimDevice
from subway_rl.states import StateClassifier, collect_sim
from subway_rl.states import train as train_states
from subway_rl.train_bc import train as train_bc

TAPS = {"SAVE_ME": [[0.5, 0.9]], "GAME_OVER": [[0.5, 0.85]], "MENU": [[0.5, 0.5]], "OTHER": [[0.5, 0.5]]}


def test_end_to_end(tmp_path):
    collect_sim(tmp_path / "states", n=800, seed=1)
    acc = train_states(tmp_path / "states", tmp_path / "state.pt", epochs=2)
    assert acc > 0.5
    clf = StateClassifier(tmp_path / "state.pt")
    record_demo(SimDevice(seed=5, human="expert", auto_restart=True), tmp_path / "s", max_frames=600,
                minutes=1e9, show=False, clf=clf)
    ss = list_sessions(tmp_path / "s")
    ds = BCDataset(ss, LabelCfg())
    fr, hi, y = ds[10]
    assert fr.shape == (4, 160, 96, 3) and hi.shape == (48,)
    assert sum(ds.stats()["counts"][1:]) > 0
    train_bc(str(tmp_path / "s"), str(tmp_path / "p.pt"), epochs=1, workers=0, max_steps_per_epoch=3)
    agent = AgentRuntime(make_backend(str(tmp_path / "p.pt")))
    res = play(SimDevice(seed=9), agent, clf, TAPS, episodes=1, show=False, max_episode_s=5)
    assert len(res) == 1
    from subway_rl.export import export_policy, export_state
    export_policy(str(tmp_path / "p.pt"), str(tmp_path / "p.onnx"))
    export_state(str(tmp_path / "state.pt"), str(tmp_path / "s.onnx"))
    a2 = AgentRuntime(make_backend(str(tmp_path / "p.onnx")))
    img = np.zeros((160, 96, 3), np.uint8)
    _, p1 = agent.step(img)
    _, p2 = a2.step(img)


def test_dagger_windows(tmp_path):
    """HG-DAgger penceresi: sadece insan müdahalesi çevresindeki kareler örnek olur."""
    import numpy as np
    from subway_rl.dataset import SessionLabels
    from subway_rl.session import Session, SessionWriter
    w = SessionWriter(tmp_path, "dagger", {"label_shift_ms": 0})
    img = np.zeros((160, 96, 3), np.uint8)
    for i in range(200):  # 10 sn, 20 Hz
        w.add_frame(img, i * 50_000_000)
    w.add_event(100 * 50_000_000, 1, "human")     # 5. saniyede insan SOL
    w.add_event(40 * 50_000_000, 2, "agent")      # 2. saniyede ajan SAĞ (müdahale yok)
    w.close()
    s = Session(w.dir)
    all_ = SessionLabels(s, LabelCfg(dagger_mode="all"))
    win = SessionLabels(s, LabelCfg(dagger_mode="windows"))
    assert len(all_.idx) == 200 and all_.labels[40] == 2
    assert set(win.idx.tolist()) == set(range(80, 107))   # [-1.0 sn, +0.3 sn]
    assert win.labels[100] == 1
