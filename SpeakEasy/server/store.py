"""Storage. Everything is kept on local disk (needed anyway to retrain on the audio).
S3 and Postgres are optional mirrors, switched on by env vars:
  S3_BUCKET (+ S3_PREFIX)   -> every recording is also uploaded with boto3
  DATABASE_URL              -> every attempt is also inserted into Postgres (schema.sql)
Mirror failures are logged and counted (see /health), they never block the speaker."""
import json, os, time, uuid, logging

log = logging.getLogger("speakeasy.store")


class S3Mirror:
    def __init__(self, bucket, prefix="speakeasy/"):
        import boto3
        self.s3, self.bucket, self.prefix = boto3.client("s3"), bucket, prefix

    def put_audio(self, key, data):
        self.s3.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=data, ContentType="audio/wav")
        return f"s3://{self.bucket}/{self.prefix}{key}"


class PgMirror:
    def __init__(self, dsn):
        import psycopg
        self.dsn = dsn
        with psycopg.connect(dsn) as c:
            c.execute(open(os.path.join(os.path.dirname(__file__), "schema.sql")).read())

    def add_session(self, s):
        import psycopg
        with psycopg.connect(self.dsn) as c:
            c.execute("INSERT INTO speakeasy_sessions(id) VALUES (%s) ON CONFLICT DO NOTHING", (s["id"],))

    def add_attempt(self, sid, a):
        import psycopg
        with psycopg.connect(self.dsn) as c:
            c.execute("INSERT INTO speakeasy_attempts(id,session_id,phase,phrase_id,phrase,retry,model,transcript,wer,audio_key,heldout)"
                      " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                      (a["id"], sid, a["phase"], a["phrase_id"], a["phrase"], a["retry"], a["model"],
                       a["transcript"], a["wer"], a.get("audio_key"), a["heldout"]))

    def update_session(self, sid, **kw):
        import psycopg
        with psycopg.connect(self.dsn) as c:
            for k, v in kw.items():
                if k in ("baseline_mean", "baseline_std", "final_wer"):
                    c.execute(f"UPDATE speakeasy_sessions SET {k}=%s WHERE id=%s", (v, sid))


class Store:
    def __init__(self, root):
        self.root = root
        os.makedirs(os.path.join(root, "sessions"), exist_ok=True)
        self.s3 = S3Mirror(os.environ["S3_BUCKET"], os.environ.get("S3_PREFIX", "speakeasy/")) if os.environ.get("S3_BUCKET") else None
        self.pg = PgMirror(os.environ["DATABASE_URL"]) if os.environ.get("DATABASE_URL") else None
        self.mirror_errors = 0

    def _dir(self, sid):
        if not sid.replace("-", "").isalnum():
            raise ValueError("bad session id")
        return os.path.join(self.root, "sessions", sid)

    def _try(self, fn, *a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa
            self.mirror_errors += 1
            log.error("mirror failed: %s", e)

    def new_session(self):
        sid = uuid.uuid4().hex[:16]
        os.makedirs(os.path.join(self._dir(sid), "audio"))
        s = dict(id=sid, created=time.time(), phase="calibration", attempts=[], queue=[], diluted_words=[],
                 updates=[], baseline=None, final=None, has_state=False)
        self.save(s)
        if self.pg: self._try(self.pg.add_session, s)
        return s

    def save(self, s):
        p = os.path.join(self._dir(s["id"]), "session.json")
        json.dump(s, open(p + ".tmp", "w"), indent=1)
        os.replace(p + ".tmp", p)

    def get(self, sid):
        p = os.path.join(self._dir(sid), "session.json")
        if not os.path.exists(p):
            return None
        return json.load(open(p))

    def audio_path(self, sid, name):
        return os.path.join(self._dir(sid), "audio", name)

    def add_attempt(self, s, a, wav: bytes):
        name = f"{a['id']}.wav"
        with open(self.audio_path(s["id"], name), "wb") as f:
            f.write(wav)
        a["audio"] = name
        if self.s3:
            a["audio_key"] = self._try(self.s3.put_audio, f"{s['id']}/{name}", wav)
        s["attempts"].append(a)
        self.save(s)
        if self.pg: self._try(self.pg.add_attempt, s["id"], a)

    def state_path(self, sid, name="adapter.pt"):
        return os.path.join(self._dir(sid), name)
