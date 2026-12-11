"""WER utilities. Same normalisation as your train_base.py (BasicTextNormalizer)."""
import re

try:  # same normaliser you used for the 45% eval WER
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer
    _norm = BasicTextNormalizer()
except Exception:  # pragma: no cover
    _norm = None


def clean(t: str) -> str:
    """Your prepare_manifests.py cleaning (hyphens become spaces first)."""
    t = str(t).lower().replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", "", t)).strip()


def normalize(t: str) -> str:
    t = _norm(t) if _norm else clean(t)
    return re.sub(r"\s+", " ", t).strip()


def edit_distance(r, h):
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    """Word error rate of one utterance. Can exceed 1.0 (many insertions)."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


def corpus_wer(pairs):
    """Total errors / total reference words (what Trainer-style eval reports)."""
    errs = words = 0
    for ref, hyp in pairs:
        r, h = normalize(ref).split(), normalize(hyp).split()
        errs += edit_distance(r, h) if r else len(h)
        words += len(r)
    return errs / words if words else 0.0
