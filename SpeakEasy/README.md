# SpeakEasy

**Speech tools that understand every voice.** SpeakEasy collects speech from people with dysarthria and uses it to train and personalize a speech-to-text model, so dictation and voice assistants work for people they usually fail.

> Challenge theme: **[FILL IN: e.g. Wildcard, intelligent systems for the future of work]**  
> Team: **[FILL IN names]**  
> Demo video: **[FILL IN link]**  
> Live site: **[FILL IN your GitHub Pages link]**

## The problem
Dysarthria (slurred, slow or effortful speech from conditions such as cerebral palsy, ALS or Parkinson's) is poorly handled by mainstream speech recognition. People who most need voice control and dictation are the ones it understands least. Public data is small and spread across a few research datasets.

## What it does
1. **A free, accessible recording site** (this repo's `index.html`, hosted on GitHub Pages). People read phrases aloud; recordings stay in their browser until they export a zip with 16 kHz WAV files, a metadata CSV and a training-ready manifest. No account and no server.
2. **A fine-tuned Whisper model.** `openai/whisper-small.en` adapted with LoRA (r=64) on TORGO, UA-Speech and our own recordings.
3. **Per-speaker personalization** (runs in Google Colab, free GPU). After a 50-sentence calibration (the phrases from the Recording Instructions document), each phrase is scored by WER. If the score is high, the model learns from that recording and the person says it again; similar phrases are queued; a bad update is undone. Some phrases are held out, so the final WER is measured on phrases the model never trained on.

## AI approach and architecture
```
Browser (GitHub Pages)  --export zip-->  Colab / GPU
  record, hear, score                      baseline_wer.py   baseline WER distribution
                                           server/           FastAPI: score, update LoRA, finalize
                                           train_base.py     (shared model training, not in this repo)
```
- **Model:** Whisper-small.en + LoRA adapter (q,k,v,out_proj,fc1,fc2; r=64, alpha=128).
- **Result:** best checkpoint 45.05% WER on held-out speakers (TORGO F04, M03 and UA-Speech F03). This is a real improvement for hard speech but not a solved problem.
- **Personalization rules:** WER > 0.15 triggers a LoRA update and a retry (max 2); WER > 0.30 adds up to 10 related phrases; WER > 0.50 drops conflicting standard data from later updates; a re-ask that gets 0.10 worse undoes the update; every 7th phrase is held out for an honest overall WER.
- **Tests:** `server/tests` (15 tests on a tiny stand-in model: scoring, rules, rollback, held-out logic, API key).

## How IBM Bob was used
**[FILL IN honestly: what you did with Bob, e.g. generated tests, reviewed code, wrote docs. Do not claim anything you did not do.]**

## Run it
**Collect data (no cost, no server):** open the site, record, tap **Export data**.  
**Train or personalize (free Colab GPU):** open `colab/SpeakEasy_Colab.ipynb` in Google Colab, set the paths in the first cell and run top to bottom.  
**Server locally:** see "Run the server" below.

## Data and limits
- Trained on TORGO (academic, non-profit use; cite Rudzicz et al.) and UA-Speech (license not stated on the Hugging Face copy). Check each dataset's terms before redistributing a model or data.
- Live personalization needs a GPU, so it runs in Colab for now.
- Recordings and model weights are not stored in this repo.

## Next steps
Larger and more varied speaker set, a permanent hosted server, a downloadable model for Handy and other dictation apps, evaluation with more speakers.

## Run the server

Implements the pipeline: calibration, baseline WER, per-phrase personalization loop, final LoRA, overall WER.

### 1. Baseline WER distribution (run once, on a GPU / Colab)
    python baseline_wer.py --manifest manifests/eval.jsonl --audio-dir <audio root> \
        --model-id openai/whisper-small.en --adapter <your adapter dir>
Writes `data/baseline.json` (mean, std, quantiles, per speaker and source). If you trained the merged model, pass `--model-id <merged dir>` and no `--adapter`.

### 2. Phrase bank (already built: 50 calibration sentences (from the Recording Instructions document) + 500 bank, 50% aligned / 50% everyday)
    python build_phrases.py --manifest manifests/train.jsonl   # optional: take the aligned half from your real TORGO/UA rows

### 3. Run the server
    export MODEL_ID=openai/whisper-small.en  ADAPTER_DIR=<your adapter dir>     # or MODEL_ID=<merged dir>, no adapter
    export REPLAY_MANIFEST=manifests/train.jsonl  REPLAY_AUDIO_DIR=<audio root>  # default-model data mixed into updates
    export API_KEY=...   S3_BUCKET=...   DATABASE_URL=postgresql://...          # all optional
    uvicorn server:create_app --factory --host 0.0.0.0 --port 8000
Open http://localhost:8000 : the server serves the top-level `index.html` and the page connects by itself.
If you open the page somewhere else (for example GitHub Pages), paste the server address into the "Server address" box. It must be https.

### Rules (data/ planner.py `Config`)
| step | rule |
|---|---|
| 6 | first take is scored with the default model |
| 8 | WER > 0.30: up to 10 related phrases queued (hard words, short pieces, similar bank phrases) |
| 9 | WER > 0.50: replay rows sharing words with the phrase are dropped from future updates |
| 11 | WER > 0.15: LoRA update on the personal adapter, then the phrase is asked again (max 2 re-asks) |
| safety | if the re-ask is 0.10 worse, the update is undone |
| final | LoRA over all takes; every 7th phrase is held out and never trained on, so the overall WER is honest; if the final model is worse on 3+ held-out phrases the earlier adapter is kept |

Thresholds 0.30 (variations) and the re-ask cap are my choices; change them in `planner.Config`.
Per-speaker adapters are saved in `runtime/sessions/<id>/personal_adapter` and load with `PeftModel.from_pretrained`.

### Tests
    python make_test_fixture.py <dir with tokenizer/config files> <tiny out>; TINY_MODEL=<tiny out> python -m pytest tests -q
(Uses a tiny random Whisper: checks logic and plumbing, not accuracy. S3 and Postgres mirrors are not tested.)
