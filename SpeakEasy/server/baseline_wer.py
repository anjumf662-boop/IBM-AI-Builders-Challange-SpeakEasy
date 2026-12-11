#!/usr/bin/env python3
"""Baseline WER distribution of your trained model on the dysarthric eval data.

  python baseline_wer.py --manifest manifests/eval.jsonl --audio-dir /path/to/audio \
      --model-id openai/whisper-small.en --adapter /content/drive/MyDrive/SpeakEasy/.../adapter

Writes data/baseline.json (mean, std, quantiles, per speaker, per source) and
baseline_utterances.csv. The server uses it to place a new speaker's calibration WER
(z-score and percentile). Per-utterance WER is used (mean and std over utterances),
which differs from the corpus WER that Trainer reports (errors / total words).
"""
import argparse, csv, json, os, time
import numpy as np
from asr import ASR, load_audio
from wer import wer, corpus_wer, clean

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--audio-dir", default=None)
ap.add_argument("--model-id", default="openai/whisper-small.en")
ap.add_argument("--adapter", default=None)
ap.add_argument("--processor-dir", default=None)
ap.add_argument("--limit", type=int, default=0, help="0 = every row")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "baseline.json"))
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.manifest)]
rows = [r for r in rows if r.get("source") != "speakeasy" or True]
if a.limit:
    import random
    random.Random(0).shuffle(rows); rows = rows[:a.limit]
asr = ASR(a.model_id, adapter=a.adapter, processor_dir=a.processor_dir)
res, t0 = [], time.time()
for i, r in enumerate(rows, 1):
    p = r["path"] if os.path.isabs(r["path"]) or not a.audio_dir else os.path.join(a.audio_dir, r["path"])
    try:
        hyp = asr.transcribe(load_audio(p), "default")
    except Exception as e:
        print("skip", p, e); continue
    res.append(dict(path=r["path"], speaker=r.get("speaker", ""), source=r.get("source", ""), ref=clean(r["text"]),
                    hyp=hyp, wer=wer(r["text"], hyp)))
    if i % 50 == 0:
        print(f"{i}/{len(rows)}  running mean WER {np.mean([x['wer'] for x in res]):.3f}  ({time.time()-t0:.0f}s)")

w = np.array([x["wer"] for x in res])
def grp(key):
    out = {}
    for k in sorted({x[key] for x in res}):
        g = [x for x in res if x[key] == k]
        gw = np.array([x["wer"] for x in g])
        out[k] = dict(n=len(g), mean=float(gw.mean()), std=float(gw.std()), corpus_wer=corpus_wer((x["ref"], x["hyp"]) for x in g))
    return out
summary = dict(n=len(res), mean=float(w.mean()), std=float(w.std()), median=float(np.median(w)),
               quantiles={str(q): float(np.percentile(w, q)) for q in (10, 25, 50, 75, 90, 95)},
               corpus_wer=corpus_wer((x["ref"], x["hyp"]) for x in res),
               per_speaker=grp("speaker"), per_source=grp("source"), sorted=sorted(float(x) for x in w),
               model=a.model_id, adapter=a.adapter, manifest=a.manifest)
json.dump(summary, open(a.out, "w"), indent=1)
with open(os.path.join(os.path.dirname(a.out), "baseline_utterances.csv"), "w", newline="") as f:
    cw = csv.DictWriter(f, fieldnames=list(res[0])); cw.writeheader(); cw.writerows(res)
print(f"\nutterances {summary['n']}  mean WER {summary['mean']:.3f}  std {summary['std']:.3f}  corpus WER {summary['corpus_wer']:.3f}")
for k, v in summary["per_source"].items():
    print(f"  source {k:10s} n={v['n']:5d} mean={v['mean']:.3f} std={v['std']:.3f}")
for k, v in summary["per_speaker"].items():
    print(f"  speaker {k:16s} n={v['n']:5d} mean={v['mean']:.3f} std={v['std']:.3f}")
print("wrote", a.out)
