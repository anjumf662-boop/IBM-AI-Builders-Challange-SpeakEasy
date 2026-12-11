-- Postgres schema used by store.PgMirror (created automatically if missing)
CREATE TABLE IF NOT EXISTS speakeasy_sessions (
  id text PRIMARY KEY, created_at timestamptz DEFAULT now(), baseline_mean real, baseline_std real, final_wer real);
CREATE TABLE IF NOT EXISTS speakeasy_attempts (
  id text PRIMARY KEY, session_id text REFERENCES speakeasy_sessions(id), phase text, phrase_id text, phrase text,
  retry int, model text, transcript text, wer real, audio_key text, heldout boolean, created_at timestamptz DEFAULT now());
