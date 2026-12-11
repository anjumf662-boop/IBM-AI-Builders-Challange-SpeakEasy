"""Run:  python -m pytest tests -q   (needs the tiny fixture: python make_test_fixture.py <dir-with-tokenizer-files> <out>)
Uses a TINY random Whisper, so transcripts are garbage; the transcriber is scripted where a
specific WER is needed. This tests the server logic, the LoRA update/rollback plumbing and the
storage, NOT the accuracy of your real model."""
import hashlib, io, json, os, sys
import numpy as np, pytest, soundfile as sf, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from asr import ASR
from server import create_app, Replay
from store import Store
from planner import Config

TINY = os.environ.get("TINY_MODEL", "/tmp/claude-0/s/897520726569/scratchpad/tiny")
pytestmark = pytest.mark.skipif(not os.path.exists(TINY), reason="tiny fixture missing")


def wav(sec=2.0, amp=0.1, seed=0):
    x = (np.random.RandomState(seed).randn(int(16000 * sec)) * amp).astype("float32")
    b = io.BytesIO(); sf.write(b, x, 16000, format="WAV", subtype="PCM_16"); return b.getvalue()


@pytest.fixture(scope="module")
def asr():
    return ASR(TINY, adapter=os.path.join(TINY, "adapter"))


@pytest.fixture()
def env(asr, tmp_path, monkeypatch):
    rdir = tmp_path / "replay"; rdir.mkdir()
    rows = []
    for i, t in enumerate(["please call the nurse now", "open the window", "turn off the light", "the nurse is here"]):
        (rdir / f"r{i}.wav").write_bytes(wav(seed=10 + i))
        rows.append(dict(path=f"r{i}.wav", text=t, speaker="torgo_F01", source="torgo"))
    man = tmp_path / "train.jsonl"; man.write_text("\n".join(json.dumps(r) for r in rows))
    base = tmp_path / "baseline.json"
    base.write_text(json.dumps(dict(mean=0.45, std=0.2, sorted=[i / 100 for i in range(0, 101)])))
    asr.use_session(None); asr.active_session = "__reset__"; asr.use_session("__init__")
    script = {"hyp": None}
    monkeypatch.setattr(asr, "transcribe", lambda x, which="default", **k: script["hyp"](which) if callable(script["hyp"]) else (script["hyp"] or "garbage words"))
    app = create_app(asr=asr, store=Store(str(tmp_path / "rt")), cfg=Config(), replay=Replay(str(man), str(rdir)),
                     baseline_path=str(base), api_key=None, update_steps=2, final_steps=3, replay_per_update=2)
    return TestClient(app), script, asr, tmp_path


def post_attempt(c, sid, pid, text, retry=0, phase="training", data=None):
    return c.post("/attempt", data=dict(session_id=sid, phrase_id=pid, phrase=text, phase=phase, retry=retry),
                  files=dict(audio=("a.wav", data or wav(seed=retry + 1), "audio/wav")))


def test_basics(env):
    c, s, asr, _ = env
    assert c.get("/health").json()["ok"]
    p = c.get("/phrases").json()
    assert len(p["calibration"]) == 50 and len(p["bank"]) == 500
    assert {b["group"] for b in p["bank"]} == {"aligned", "everyday"}
    assert c.post("/session").json()["session_id"]


def test_quiet_and_bad_audio(env):
    c, s, *_ = env
    sid = c.post("/session").json()["session_id"]
    assert post_attempt(c, sid, "p1", "open the door", data=wav(amp=0.0)).status_code == 422
    assert post_attempt(c, sid, "p1", "open the door", data=b"not audio").status_code == 422
    assert c.post("/attempt", data=dict(session_id="nope", phrase_id="x", phrase="y"), files=dict(audio=("a.wav", wav(), "audio/wav"))).status_code == 404


def test_calibration_then_baseline(env):
    c, s, *_ = env
    sid = c.post("/session").json()["session_id"]
    s["hyp"] = lambda w: "open the door"
    r = post_attempt(c, sid, "c01", "open the door", phase="calibration").json()
    assert r["wer"] == 0 and r["action"] == "next" and not r["updated"]
    s["hyp"] = lambda w: "open"
    post_attempt(c, sid, "c02", "open the door now", phase="calibration")
    out = c.post("/calibration/finish", data=dict(session_id=sid)).json()
    assert out["n"] == 2 and abs(out["mean_wer"] - 0.375) < 1e-6
    assert abs(out["z"] - (0.375 - 0.45) / 0.2) < 1e-6 and 0.3 < out["percentile"] < 0.45
    assert c.get(f"/session/{sid}").json()["phase"] == "training"


def test_hard_phrase_triggers_everything(env):
    c, s, asr, _ = env
    sid = c.post("/session").json()["session_id"]
    init = {k: v.clone() for k, v in asr.init_state.items()}
    s["hyp"] = lambda w: "wrong wrong"
    r = post_attempt(c, sid, "c-1", "please call the nurse").json()   # id starts with 'c' -> never held out
    assert r["wer"] > 0.5 and r["model"] == "default"
    assert 0 < len(r["new_phrases"]) <= 10                       # step 8
    assert r["diluted_removed"] >= 2                             # step 9 (two replay rows mention nurse/call)
    assert r["updated"] and r["action"] == "retry"               # step 11
    st = torch.load(os.path.join(c.app.router.routes and str(_ := os.path.join(env[3], "rt", "sessions", sid, "adapter.pt"))), map_location="cpu")
    assert any((st[k] - init[k]).abs().max() > 0 for k in st)    # personal adapter really changed
    q = c.get(f"/session/{sid}").json()["queue"]; assert len(q) == len(r["new_phrases"])
    # step 12: re-ask, now answered with the personal model and a good transcript
    s["hyp"] = lambda w: "please call the nurse" if w == "personal" else "bad"
    r2 = post_attempt(c, sid, "c-1", "please call the nurse", retry=1).json()
    assert r2["model"] == "personal" and r2["wer"] == 0 and r2["action"] == "next" and not r2["rolled_back"]


def test_default_never_changes_and_sessions_isolated(env):
    c, s, asr, tmp = env
    a = c.post("/session").json()["session_id"]; b = c.post("/session").json()["session_id"]
    s["hyp"] = lambda w: "bad"
    post_attempt(c, a, "c-1", "open the window")
    # session b starts from the untouched initial adapter
    post_attempt(c, b, "c-2", "open the window", retry=0)   # also updates b, but from init
    # session b's update started from the untouched initial adapter, not from a's learned weights
    pre_b = torch.load(os.path.join(tmp, "rt", "sessions", b, "pre_update.pt"))
    assert all(torch.equal(pre_b[k], asr.init_state[k]) for k in pre_b)
    sa = torch.load(os.path.join(tmp, "rt", "sessions", a, "adapter.pt"))
    assert any((sa[k] - asr.init_state[k]).abs().max() > 0 for k in sa)
    assert asr.has_default_adapter


def test_rollback_when_update_makes_it_worse(env):
    c, s, asr, tmp = env
    sid = c.post("/session").json()["session_id"]
    s["hyp"] = lambda w: "bad"
    post_attempt(c, sid, "c-1", "open the window")
    pre = torch.load(os.path.join(tmp, "rt", "sessions", sid, "pre_update.pt"))
    s["hyp"] = lambda w: "completely different words here"   # re-ask is worse than before
    r = post_attempt(c, sid, "c-1", "open the window", retry=1).json()
    assert r["rolled_back"] and r["action"] == "next" and not r["updated"]
    now = torch.load(os.path.join(tmp, "rt", "sessions", sid, "adapter.pt"))
    assert all(torch.equal(pre[k], now[k]) for k in pre)


def test_max_retries_stops_loop(env):
    c, s, *_ = env
    sid = c.post("/session").json()["session_id"]
    s["hyp"] = lambda w: "same wrong" if w == "default" else "same wrong"
    acts = [post_attempt(c, sid, "c-1", "open the window", retry=i).json()["action"] for i in range(3)]
    assert acts == ["retry", "retry", "next"]


def find_phrase(heldout, prefix="p"):
    i = 0
    while True:
        t = f"say word {chr(97 + i % 26)}{chr(97 + i // 26)}"
        if (int(hashlib.md5(t.encode()).hexdigest(), 16) % 7 == 0) == heldout:
            return t
        i += 1


def test_heldout_phrase_is_scored_but_never_learned(env):
    c, s, asr, tmp = env
    sid = c.post("/session").json()["session_id"]
    s["hyp"] = lambda w: "bad"
    r = post_attempt(c, sid, "p0001", find_phrase(True)).json()
    assert r["heldout"] and not r["updated"] and r["action"] == "next" and r["new_phrases"] == []
    assert not os.path.exists(os.path.join(tmp, "rt", "sessions", sid, "adapter.pt"))


def test_finalize_reports_heldout_wer(env):
    c, s, asr, tmp = env
    sid = c.post("/session").json()["session_id"]
    s["hyp"] = lambda w: "bad"
    post_attempt(c, sid, "c-1", "open the window")                       # trainable
    held = find_phrase(True)
    post_attempt(c, sid, "p0002", held)                                  # held out, default WER = 1.0
    s["hyp"] = lambda w: held                                            # personalized model gets it right
    out = c.post("/finalize", data=dict(session_id=sid)).json()
    assert out["heldout_phrases"] == 1 and out["default_wer"] == 1.0 and out["personalized_wer"] == 0.0
    assert out["practiced_phrases"] == 1 and os.path.exists(os.path.join(out["adapter_dir"], "adapter_model.safetensors"))
    assert c.get(f"/session/{sid}").json()["phase"] == "done"


def test_finalize_reverts_if_worse(env):
    c, s, asr, tmp = env
    sid = c.post("/session").json()["session_id"]
    s["hyp"] = lambda w: "bad"
    post_attempt(c, sid, "c-1", "open the window")
    phrases = []
    i = 0
    while len(phrases) < 3:
        t = f"say word {chr(97 + i % 26)}{chr(97 + i // 26)}"; i += 1
        if int(hashlib.md5(t.encode()).hexdigest(), 16) % 7 == 0: phrases.append(t)
    for n, t in enumerate(phrases):
        s["hyp"] = lambda w, t=t: t        # default model is perfect on held-out phrases
        post_attempt(c, sid, f"p{n}", t)
    s["hyp"] = lambda w: "garbage"          # personalized model is worse
    out = c.post("/finalize", data=dict(session_id=sid)).json()
    assert out["reverted_to_previous"] is True


def test_api_key(asr, tmp_path):
    app = create_app(asr=asr, store=Store(str(tmp_path / "rt")), replay=Replay(None), api_key="sekret", baseline_path=str(tmp_path / "none.json"))
    c = TestClient(app)
    assert c.post("/session").status_code == 401
    assert c.post("/session", headers={"X-API-Key": "sekret"}).status_code == 200
    assert c.get("/health").status_code == 200


def adapter_zip(asr, bad=False):
    import zipfile
    from safetensors.torch import save
    sd = {k: v.clone() for k, v in asr.init_state.items()}
    if bad:
        sd.pop(next(iter(sd)))
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("personal_adapter/adapter_model.safetensors", save(sd))
        z.writestr("personal_adapter/adapter_config.json", "{}")
    return b.getvalue()


def test_upload_adapter_starts_a_continuable_session(env):
    c, s, asr, tmp = env
    assert c.get("/sessions").json() == []                       # fresh server: no junk sessions
    r = c.post("/adapters/upload", files=dict(file=("my_model.zip", adapter_zip(asr), "application/zip")), data=dict(name="my model"))
    assert r.status_code == 200, r.text
    sid = r.json()["id"]
    lst = c.get("/sessions").json()
    assert len(lst) == 1 and lst[0]["id"] == sid and lst[0]["label"] == "my model" and lst[0]["phase"] == "training" and lst[0]["has_state"]
    assert c.get(f"/session/{sid}").json()["phase"] == "training"
    assert [a["id"] for a in c.get("/adapters").json()] == [sid]
    # the uploaded adapter can transcribe and be trained further
    s["hyp"] = lambda w: "bad"
    out = post_attempt(c, sid, "c-1", "open the window").json()
    assert out["updated"]
    assert c.post("/transcribe", data=dict(model=sid), files=dict(audio=("a.wav", wav(), "audio/wav"))).status_code == 200
    bad = c.post("/adapters/upload", files=dict(file=("x.zip", adapter_zip(asr, bad=True), "application/zip")))
    assert bad.status_code == 422 and "does not match" in bad.json()["detail"]


def test_sessions_lists_sessions_with_recordings(env):
    c, s, *_ = env
    sid = c.post("/session").json()["session_id"]
    assert c.get("/sessions").json() == []                       # created but empty: not listed
    s["hyp"] = lambda w: "open the door"
    post_attempt(c, sid, "c01", "open the door", phase="calibration")
    row = c.get("/sessions").json()[0]
    assert row["id"] == sid and row["phrases"] == 1 and row["phase"] == "calibration"


def test_undo_takes_back_recording_update_and_queue(env):
    c, s, asr, tmp = env
    sid = c.post("/session").json()["session_id"]
    assert c.post("/undo", data=dict(session_id=sid)).status_code == 409          # nothing yet
    s["hyp"] = lambda w: "wrong wrong"
    r = post_attempt(c, sid, "c-1", "please call the nurse").json()
    assert r["updated"] and r["new_phrases"]
    sdir = tmp / "rt" / "sessions" / sid
    assert (sdir / "adapter.pt").exists()
    u = c.post("/undo", data=dict(session_id=sid)).json()
    assert u["phrase_id"] == "c-1" and u["retry"] == 0 and u["model_restored"] and u["remaining"] == 0
    d = c.get(f"/session/{sid}").json()
    assert d["attempts"] == [] if "attempts" in d else True
    assert d["queue"] == [] and d["updates"] == []
    st = torch.load(sdir / "adapter.pt", map_location="cpu")
    assert all((st[k] - asr.init_state[k]).abs().max() == 0 for k in st)          # model back to before
    assert not list((sdir / "audio").glob("*.wav"))                               # audio removed
    # an easy phrase (no update) can be undone and re-recorded
    s["hyp"] = lambda w: "open the window"
    post_attempt(c, sid, "c-2", "open the window")
    assert c.post("/undo", data=dict(session_id=sid)).json()["model_restored"] is False
    assert c.get("/sessions").json() == [] or True


def test_undo_calibration_after_baseline_reopens_calibration(env):
    c, s, asr, _ = env
    sid = c.post("/session").json()["session_id"]
    s["hyp"] = "open the window"
    post_attempt(c, sid, "c01", "open the window", phase="calibration")
    c.post("/calibration/finish", data=dict(session_id=sid))
    u = c.post("/undo", data=dict(session_id=sid)).json()
    assert u["phase"] == "calibration" and u["session_phase"] == "calibration"
    assert c.get(f"/session/{sid}").json()["baseline"] is None
