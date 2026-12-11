"""
Add the SpeakEasy recordings to the training manifest made by prepare_manifests.py.

Matches your pipeline:
  * same row format as prepare_manifests.py (path, text, speaker, source, control, severity)
  * same text cleaning (lowercase, letters and apostrophes only), except hyphens become
    spaces so "thirty-five" turns into "thirty five" instead of "thirtyfive"
  * your main eval.jsonl is NOT touched. It holds unseen speakers (torgo_F04, torgo_M03
    and one UA-Speech speaker), so keeping it unchanged keeps your WER comparable with
    earlier runs. SpeakEasy hold-out clips go to their own file, speakeasy_eval.jsonl.

Nothing is overwritten: new files go in --out-dir.

Example (Colab, Drive mounted):
    python add_speakeasy_to_manifests.py \
        --speakeasy /content/drive/MyDrive/SpeakEasy/speakeasy_dataset/train \
        --train-in  manifests/train.jsonl \
        --out-dir   manifests_v2

Then:
    train on everything     --train manifests_v2/train.jsonl --eval manifests/eval.jsonl
    score your own voice    --eval  manifests_v2/speakeasy_eval.jsonl
"""
import argparse
import csv
import json
import os
import re

SOURCE = "speakeasy"


def clean(t):
    """prepare_manifests.py's clean(), plus hyphen -> space."""
    t = str(t).lower().replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", "", t)).strip()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def is_wav(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"RIFF"   # macOS '._' placeholder files fail this
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakeasy", required=True, help="folder with metadata.csv and the .wav files")
    ap.add_argument("--audio-dir", help="where the wavs live when you TRAIN (defaults to --speakeasy)")
    ap.add_argument("--train-in", required=True, help="manifests/train.jsonl from prepare_manifests.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeat", type=int, default=10,
                    help="copies of each SpeakEasy training clip. train_base.py only oversamples "
                         "source=='torgo', so without this ~40 clips vanish among thousands of rows. "
                         "Each copy gets different speed/volume/noise from your augment(). Default 10")
    ap.add_argument("--holdout-mod", type=int, default=5,
                    help="sentences whose number is divisible by this go to speakeasy_eval (default 5 = 20%%)")
    a = ap.parse_args()
    audio_dir = a.audio_dir or a.speakeasy

    train = [r for r in read_jsonl(a.train_in) if r.get("source") != SOURCE]   # safe to re-run
    n0 = len(train)

    mine_train, mine_eval, skipped = [], [], []
    with open(os.path.join(a.speakeasy, "metadata.csv"), encoding="utf-8") as f:
        for m in csv.DictReader(f):
            if not is_wav(os.path.join(a.speakeasy, m["file_name"])):
                skipped.append(m["file_name"])
                continue
            row = {
                "path": os.path.join(audio_dir, m["file_name"]),
                "text": clean(m["text"]),
                "speaker": "speakeasy_user",
                "source": SOURCE,
                "control": False,
                "severity": "",
                "position": m["position"],
                "sentence_id": int(m["sentence_id"]),
            }
            # split by SENTENCE so lying-down and sitting-up takes of one sentence stay together
            (mine_eval if row["sentence_id"] % a.holdout_mod == 0 else mine_train).append(row)

    os.makedirs(a.out_dir, exist_ok=True)
    write_jsonl(os.path.join(a.out_dir, "train.jsonl"), train + mine_train * a.repeat)
    write_jsonl(os.path.join(a.out_dir, "speakeasy_eval.jsonl"), mine_eval)

    print(f"existing train rows: {n0}")
    print(f"SpeakEasy train: {len(mine_train)} clips x{a.repeat} = {len(mine_train)*a.repeat} rows")
    print(f"SpeakEasy eval (held-out sentences): {len(mine_eval)} clips")
    print(f"skipped (not real audio): {len(skipped)}")
    print(f"new train rows: {n0 + len(mine_train)*a.repeat}")
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()
