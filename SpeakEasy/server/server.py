"""SpeakEasy personalization server.

Run:   uvicorn server:create_app --factory --host 0.0.0.0 --port 8000
Config (env vars): see README.md
"""
import shutil, hashlib, io, json, os, random, time, uuid, logging, zipfile
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import planner
from asr import ASR, decode_audio, load_audio
from planner import Config
from store import Store
from wer import clean, wer as wer_of, corpus_wer, normalize

HERE = os.path.dirname(os.path.abspath(__file__))
log = logging.getLogger("speakeasy")


def percentile_of(sorted_vals, x):
    """share of baseline utterances whose WER is <= x"""
    if not sorted_vals:
        return None
    return float(np.searchsorted(sorted_vals, x, side="right") / len(sorted_vals))


class Replay:
    """Default-model data (rows of your manifests/train.jsonl) mixed into every update
    so the personal adapter does not forget. Rows that overlap with phrases the
    speaker finds very hard can be 'diluted' (dropped from the mix)."""

    def __init__(self, manifest=None, audio_dir=None, seed=0):
        self.rows = []
        if manifest and os.path.exists(manifest):
            seen = set()
            for line in open(manifest):
                r = json.loads(line)
                if r.get("source") == "speakeasy":
                    continue  # the same voice would be repeated 10x; use speaker data only from the session
                if r["path"] in seen:
                    continue
                seen.add(r["path"])
                self.rows.append(dict(path=os.path.join(audio_dir, r["path"]) if audio_dir and not os.path.isabs(r["path"]) else r["path"],
                                      text=r["text"], words=set(normalize(r["text"]).split())))
        self.rng = random.Random(seed)

    def sample(self, n, diluted_words):
        dil = set(diluted_words)
        pool = [r for r in self.rows if not (r["words"] & dil)] if dil else self.rows
        out = []
        for r in self.rng.sample(pool, min(len(pool), n * 2)):
            try:
                out.append((load_audio(r["path"]), r["text"]))
            except Exception:
                continue
            if len(out) >= n:
                break
        return out

    def removed_by(self, words):
        w = set(words)
        return sum(1 for r in self.rows if r["words"] & w)


def create_app(asr: Optional[ASR] = None, store: Optional[Store] = None, cfg: Optional[Config] = None,
               replay: Optional[Replay] = None, phrases_path=None, baseline_path=None, api_key=None,
               update_steps=12, final_steps=None, replay_per_update=16):
    env = os.environ.get
    cfg = cfg or Config()
    if asr is None:
        asr = ASR(env("MODEL_ID", "openai/whisper-small.en"), adapter=env("ADAPTER_DIR") or None,
                  processor_dir=env("PROCESSOR_DIR") or None)
    store = store or Store(env("DATA_DIR", os.path.join(HERE, "runtime")))
    replay = replay if replay is not None else Replay(env("REPLAY_MANIFEST"), env("REPLAY_AUDIO_DIR"))
    api_key = api_key if api_key is not None else env("API_KEY")
    phrases = json.load(open(phrases_path or os.path.join(HERE, "data", "phrases.json")))
    bank = phrases["bank"]
    bp = baseline_path or env("BASELINE_JSON") or os.path.join(HERE, "data", "baseline.json")
    baseline = json.load(open(bp)) if os.path.exists(bp) else None
    audio_cache = {}

    app = FastAPI(title="SpeakEasy personalization server")
    app.add_middleware(CORSMiddleware, allow_origins=env("CORS_ORIGINS", "*").split(","), allow_methods=["*"], allow_headers=["*"])

    def auth(key):
        if api_key and key != api_key:
            raise HTTPException(401, "bad or missing X-API-Key")

    def sess(sid):
        s = store.get(sid) if sid else None
        if not s:
            raise HTTPException(404, "unknown session")
        return s

    def activate(s):
        st = None
        if s["has_state"]:
            st = torch.load(store.state_path(s["id"]), map_location="cpu")
        asr.use_session(s["id"], st)

    def save_state(s):
        torch.save(asr._state(), store.state_path(s["id"]))
        s["has_state"] = True

    def audio_of(s, a):
        k = (s["id"], a["audio"])
        if k not in audio_cache:
            audio_cache[k] = load_audio(store.audio_path(s["id"], a["audio"]))
        return audio_cache[k]

    def is_heldout(phrase_id, text):
        n = cfg.holdout_every
        if not n or phrase_id.startswith(("c", "v")):
            return False
        return int(hashlib.md5(clean(text).encode()).hexdigest(), 16) % n == 0

    def train_rows(s):
        return [a for a in s["attempts"] if not a["heldout"]]

    def do_update(s, focus_phrase_id, steps):
        rows = train_rows(s)
        personal = [(audio_of(s, a), a["phrase"]) for a in rows]
        focus = [(audio_of(s, a), a["phrase"]) for a in rows if a["phrase_id"] == focus_phrase_id]
        rep = replay.sample(replay_per_update, s["diluted_words"]) if replay.rows else []
        torch.save(asr._state(), store.state_path(s["id"], "pre_update.pt"))
        loss = asr.update(personal, rep, focus, steps=steps, seed=len(s["updates"]))
        save_state(s)
        return dict(loss=loss, personal=len(personal), replay=len(rep), steps=steps)

    def keep_snapshot(s, attempt_id, keep=5):
        """keep the state from before this update so the attempt can be undone; only the newest few are kept"""
        src = store.state_path(s["id"], "pre_update.pt")
        if not os.path.exists(src):
            return
        shutil.copyfile(src, store.state_path(s["id"], f"pre_{attempt_id}.pt"))
        snaps = sorted((f for f in os.listdir(os.path.dirname(src)) if f.startswith("pre_") and f != "pre_update.pt"),
                       key=lambda f: os.path.getmtime(os.path.join(os.path.dirname(src), f)))
        for f in snaps[:-keep]:
            os.remove(os.path.join(os.path.dirname(src), f))

    # ---------------------------------------------------------------- routes
    @app.get("/health")
    def health():
        return dict(ok=True, device=asr.device, has_default_adapter=asr.has_default_adapter,
                    replay_rows=len(replay.rows), baseline=bool(baseline), s3=bool(store.s3), postgres=bool(store.pg),
                    mirror_errors=store.mirror_errors)

    @app.get("/phrases")
    def get_phrases(x_api_key: Optional[str] = Header(None)):
        auth(x_api_key)
        return dict(calibration=phrases["calibration"], bank=bank, config=cfg.dict(), baseline=
                    {k: baseline[k] for k in ("mean", "std")} if baseline else None)

    @app.get("/sessions")
    def sessions(x_api_key: Optional[str] = Header(None)):
        """Saved sessions you can continue: ones with recordings or a personal adapter, newest first."""
        auth(x_api_key)
        out = []
        for sid in os.listdir(os.path.join(store.root, "sessions")):
            s = store.get(sid)
            if not s or not (s["attempts"] or s.get("has_state")):
                continue
            ids = {a["phrase_id"] for a in s["attempts"] if a["retry"] == 0}
            out.append(dict(id=sid, label=s.get("label"), created=s["created"], phase=s["phase"], phrases=len(ids),
                            has_state=bool(s.get("has_state")), uploaded=bool(s.get("uploaded"))))
        return sorted(out, key=lambda x: -x["created"])

    @app.get("/adapters")
    def adapters(x_api_key: Optional[str] = Header(None)):
        """Finished or in-progress sessions that have a personal adapter, newest first."""
        auth(x_api_key)
        out = []
        root = os.path.join(store.root, "sessions")
        for sid in os.listdir(root):
            s = store.get(sid)
            if s and s.get("has_state"):
                f = s.get("final") or {}
                out.append(dict(id=sid, label=s.get("label"), created=s["created"], phrases=len({a["phrase_id"] for a in s["attempts"]}),
                                heldout_wer=f.get("personalized_wer"), finished=s["phase"] == "done"))
        return sorted(out, key=lambda x: -x["created"])

    @app.post("/adapters/upload")
    def upload_adapter(file: UploadFile = File(...), name: str = Form(""), x_api_key: Optional[str] = Header(None)):
        """Add a personal adapter from a zip (a personal_adapter folder zipped up) so it can be chosen on the Test tab."""
        auth(x_api_key)
        from safetensors.torch import load as st_load
        data = file.file.read()
        if len(data) > 400 * 1024 * 1024:
            raise HTTPException(413, "that file is too large for an adapter")
        try:
            z = zipfile.ZipFile(io.BytesIO(data))
            members = [m for m in z.namelist() if os.path.basename(m) == "adapter_model.safetensors"]
            if len(members) != 1:
                raise ValueError
            sd = st_load(z.read(members[0]))
        except Exception:
            raise HTTPException(422, "I could not find adapter_model.safetensors in that zip. Zip the personal_adapter folder and try again.")
        if set(sd) != set(asr.init_state) or any(sd[k].shape != asr.init_state[k].shape for k in sd):
            raise HTTPException(422, "That adapter does not match the model this server runs (different size or layers).")
        s = store.new_session()
        torch.save({k: v.clone() for k, v in sd.items()}, store.state_path(s["id"]))
        s.update(has_state=True, phase="training", label=(name or os.path.splitext(file.filename or "uploaded")[0])[:60], uploaded=True)
        store.save(s)
        return dict(id=s["id"], label=s["label"])

    @app.post("/transcribe")
    def transcribe_audio(audio: UploadFile = File(...), model: str = Form("default"), x_api_key: Optional[str] = Header(None)):
        """Transcribe a recording with the standard model ("default") or with a session's personal adapter."""
        auth(x_api_key)
        try:
            x = decode_audio(audio.file.read())
        except Exception:
            raise HTTPException(422, "could not read that recording")
        if len(x) < 0.3 * 16000 or float(np.abs(x).max()) < 0.003:
            raise HTTPException(422, "I could not hear anything in that recording. Please try again.")
        if model == "default":
            return dict(text=asr.transcribe(x, "default"), model="default")
        s = sess(model)
        if not s["has_state"]:
            raise HTTPException(404, "that session has no personal adapter yet")
        with asr.lock:
            activate(s)
            text = asr.transcribe(x, "personal")
        return dict(text=text, model=model)

    @app.post("/session")
    def new_session(x_api_key: Optional[str] = Header(None)):
        auth(x_api_key)
        s = store.new_session()
        return dict(session_id=s["id"], phase=s["phase"], config=cfg.dict())

    @app.get("/session/{sid}")
    def get_session(sid: str, x_api_key: Optional[str] = Header(None)):
        auth(x_api_key)
        s = sess(sid)
        return {k: s[k] for k in ("id", "phase", "queue", "updates", "baseline", "final")} | dict(label=s.get("label"), uploaded=bool(s.get("uploaded")),
            attempts=[{k: a[k] for k in ("id", "phrase_id", "phrase", "retry", "wer", "transcript", "model", "phase", "heldout")} for a in s["attempts"]])

    @app.post("/attempt")
    def attempt(session_id: str = Form(...), phrase_id: str = Form(...), phrase: str = Form(...),
                phase: str = Form("training"), retry: int = Form(0), audio: UploadFile = File(...),
                x_api_key: Optional[str] = Header(None)):
        auth(x_api_key)
        s = sess(session_id)
        if phase not in ("calibration", "training"):
            raise HTTPException(422, "phase must be calibration or training")
        wav = audio.file.read()
        try:
            x = decode_audio(wav)
        except Exception:
            raise HTTPException(422, "could not read that recording")
        if len(x) < 0.3 * 16000 or float(np.abs(x).max()) < 0.003:
            raise HTTPException(422, "I could not hear anything in that recording. Please try again.")
        activate(s)
        heldout = phase == "training" and is_heldout(phrase_id, phrase)
        which = "default" if (retry == 0 or heldout) else "personal"
        hyp = asr.transcribe(x, which)
        w = wer_of(phrase, hyp)

        a = dict(id=uuid.uuid4().hex[:12], phase=phase, phrase_id=phrase_id, phrase=phrase, retry=retry,
                 model=which, transcript=hyp, wer=w, heldout=heldout, ts=time.time())
        store.add_attempt(s, a, wav)
        audio_cache[(s["id"], a["audio"])] = x

        out = dict(attempt_id=a["id"], transcript=hyp, wer=w, model=which, heldout=heldout, phase=phase,
                   action="next", updated=False, rolled_back=False, new_phrases=[], diluted_removed=0)
        if phase == "calibration":
            store.save(s)
            return out

        # step 11 follow-up: did the last update help this phrase?
        prev = [b for b in s["attempts"] if b["phrase_id"] == phrase_id and b["retry"] == retry - 1 and b is not a]
        rolled = False
        if retry > 0 and prev and s["updates"] and s["updates"][-1].get("phrase_id") == phrase_id \
                and w > prev[-1]["wer"] + cfg.rollback_margin and os.path.exists(store.state_path(s["id"], "pre_update.pt")):
            asr.set_state(torch.load(store.state_path(s["id"], "pre_update.pt"), map_location="cpu"))
            save_state(s)
            s["updates"][-1]["rolled_back"] = True
            rolled = True
            out["rolled_back"] = True

        d = planner.decide(w, retry, cfg, heldout)
        if rolled:
            d.update(update=False, next="next")
        a["diluted_before"] = list(s["diluted_words"])
        a["queued"] = []
        if d["variations"]:
            asked = [b["phrase"] for b in s["attempts"]] + [q["text"] for q in s["queue"]]
            vs = planner.make_variations(phrase, hyp, bank, asked, cfg.max_variations)
            for i, v in enumerate(vs):
                q = dict(id=f"v{len(s['queue']) + 1:03d}", text=v["text"], why=v["why"], from_phrase=phrase_id)
                s["queue"].append(q)
                a["queued"].append(q["id"])
                out["new_phrases"].append(q)
        if d["dilute"]:
            words = planner.content_words(phrase)
            s["diluted_words"] = sorted(set(s["diluted_words"]) | set(words))
            out["diluted_removed"] = replay.removed_by(words)
        if d["update"]:
            info = do_update(s, phrase_id, update_steps)
            info.update(phrase_id=phrase_id, before_wer=w, ts=time.time(), attempt_id=a["id"])
            s["updates"].append(info)
            keep_snapshot(s, a["id"])
            out["updated"] = True
            out["update"] = info
        out["action"] = d["next"]
        store.save(s)
        return out

    @app.post("/undo")
    def undo(session_id: str = Form(...), x_api_key: Optional[str] = Header(None)):
        """Take back the most recent recording: remove it, undo any model update it caused,
        and remove any extra phrases it added to the practice queue."""
        auth(x_api_key)
        s = sess(session_id)
        if not s["attempts"]:
            raise HTTPException(409, "There is nothing to undo yet.")
        a = s["attempts"][-1]
        restore = None
        upd = s["updates"][-1] if s["updates"] else None
        if upd and upd.get("attempt_id") == a["id"]:
            snap = store.state_path(s["id"], f"pre_{a['id']}.pt")
            if not os.path.exists(snap):
                raise HTTPException(409, "That recording already changed your model and the saved copy from before it is gone, so it can't be undone.")
            restore = snap
        if restore:
            activate(s)
            asr.set_state(torch.load(restore, map_location="cpu"))
            save_state(s)
            s["updates"].pop()
            os.remove(restore)
        removed = [q["id"] for q in s["queue"] if q["id"] in a.get("queued", [])]
        s["queue"] = [q for q in s["queue"] if q["id"] not in removed]
        if "diluted_before" in a:
            s["diluted_words"] = a["diluted_before"]
        s["attempts"].pop()
        audio_cache.pop((s["id"], a["audio"]), None)
        try:
            os.remove(store.audio_path(s["id"], a["audio"]))
        except OSError:
            pass
        if a["phase"] == "calibration" and s["phase"] != "calibration":
            s["phase"], s["baseline"] = "calibration", None
        store.save(s)
        return dict(phrase_id=a["phrase_id"], phrase=a["phrase"], retry=a["retry"], phase=a["phase"],
                    removed_queue=removed, model_restored=bool(restore), remaining=len(s["attempts"]),
                    session_phase=s["phase"])

    @app.post("/calibration/finish")
    def calibration_finish(session_id: str = Form(...), x_api_key: Optional[str] = Header(None)):
        auth(x_api_key)
        s = sess(session_id)
        w = [a["wer"] for a in s["attempts"] if a["phase"] == "calibration" and a["retry"] == 0]
        if not w:
            raise HTTPException(422, "no calibration attempts yet")
        res = dict(n=len(w), mean_wer=float(np.mean(w)), std_wer=float(np.std(w)))
        if baseline:
            res.update(baseline_mean=baseline["mean"], baseline_std=baseline["std"],
                       z=(res["mean_wer"] - baseline["mean"]) / baseline["std"] if baseline["std"] else None,
                       percentile=percentile_of(baseline["sorted"], res["mean_wer"]) if "sorted" in baseline else None)
        s["baseline"], s["phase"] = res, "training"
        store.save(s)
        if store.pg: store._try(store.pg.update_session, s["id"], baseline_mean=res["mean_wer"], baseline_std=res["std_wer"])
        return res

    @app.post("/finalize")
    def finalize(session_id: str = Form(...), x_api_key: Optional[str] = Header(None)):
        """Final LoRA over everything collected (held-out phrases excluded), then the overall WER."""
        auth(x_api_key)
        s = sess(session_id)
        activate(s)
        rows = train_rows(s)
        if not rows:
            raise HTTPException(422, "nothing to train on yet")
        steps = final_steps or int(min(300, max(40, 3 * len(rows) / 4)))
        before = asr._state()
        info = do_update(s, None, steps)
        # held-out phrases: first take only, compared default vs personalized on the SAME audio
        held = {}
        for a in s["attempts"]:
            if a["heldout"] and a["retry"] == 0 and a["phrase_id"] not in held:
                held[a["phrase_id"]] = a
        d_w, p_w, refs, hyps_p, hyps_d = [], [], [], [], []
        for a in held.values():
            x = audio_of(s, a)
            hp = asr.transcribe(x, "personal")
            d_w.append(a["wer"]); p_w.append(wer_of(a["phrase"], hp))
            refs.append(a["phrase"]); hyps_p.append(hp); hyps_d.append(a["transcript"])
        res = dict(final_training=info, heldout_phrases=len(held))
        reverted = False
        if held:
            res.update(default_wer=float(np.mean(d_w)), personalized_wer=float(np.mean(p_w)),
                       default_wer_corpus=corpus_wer(zip(refs, hyps_d)), personalized_wer_corpus=corpus_wer(zip(refs, hyps_p)))
            if len(held) >= 3 and res["personalized_wer"] > res["default_wer"]:
                asr.set_state(before); save_state(s); reverted = True   # do not ship an adapter that is worse
        res["reverted_to_previous"] = reverted
        # practiced phrases (trained on, so optimistic): last take of each, with the final adapter
        last = {}
        for a in s["attempts"]:
            if not a["heldout"]:
                last[a["phrase_id"]] = a
        first = {}
        for a in s["attempts"]:
            if not a["heldout"] and a["retry"] == 0:
                first[a["phrase_id"]] = a
        res["practiced_phrases"] = len(last)
        res["practiced_default_wer"] = float(np.mean([a["wer"] for a in first.values()])) if first else None
        res["practiced_personalized_wer"] = float(np.mean([wer_of(a["phrase"], asr.transcribe(audio_of(s, a), "personal")) for a in last.values()])) if last else None
        res["note"] = "heldout_* numbers are the honest overall WER; practiced_* were trained on and are optimistic"
        adir = os.path.join(store._dir(s["id"]), "personal_adapter")
        asr.save_adapter(adir)
        res["adapter_dir"] = adir
        s["final"], s["phase"] = res, "done"
        store.save(s)
        if store.pg and "personalized_wer" in res: store._try(store.pg.update_session, s["id"], final_wer=res["personalized_wer"])
        return res

    # the page: server/static/index.html if that folder exists, otherwise the index.html at the top of the repo
    if os.path.isdir(os.path.join(HERE, "static")):
        app.mount("/", StaticFiles(directory=os.path.join(HERE, "static"), html=True), name="static")
    elif os.path.exists(os.path.join(HERE, "..", "index.html")):
        from fastapi.responses import FileResponse

        @app.get("/", include_in_schema=False)
        def index_page():
            return FileResponse(os.path.join(HERE, "..", "index.html"))
    return app
