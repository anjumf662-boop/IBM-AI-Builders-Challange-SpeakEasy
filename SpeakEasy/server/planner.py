"""The decision rules from your pipeline (steps 8-11), kept separate and model-free
so they can be unit-tested."""
import re
from dataclasses import dataclass, asdict
from wer import clean, normalize

STOP = set("a an the and or but of to in on at for with is are was were be been it its this that i you he she we they my your me "
           "please can could would will do did not no yes so as if then than too very just".split())


@dataclass
class Config:
    update_wer: float = 0.15       # step 11: LoRA update + re-ask above this
    variation_wer: float = 0.30    # step 8: "high WER" -> add variations
    dilute_wer: float = 0.50       # step 9: dilute related default data above this
    max_variations: int = 10       # step 8: up to 10 new variations
    max_retries: int = 2           # safety: re-asks per phrase before moving on
    rollback_margin: float = 0.10  # undo an update if the re-ask is this much worse
    holdout_every: int = 7         # every Nth training phrase is held out for the final WER (0 = none)

    def dict(self):
        return asdict(self)


def decide(wer: float, retry: int, cfg: Config, heldout: bool = False) -> dict:
    """What to do after scoring one attempt."""
    if heldout:
        return dict(variations=False, dilute=False, update=False, next="next")
    first = retry == 0
    update = wer > cfg.update_wer and retry < cfg.max_retries
    return dict(
        variations=first and wer > cfg.variation_wer,
        dilute=first and wer > cfg.dilute_wer,
        update=update,
        next="retry" if update else "next",
    )


def content_words(text: str):
    return [w for w in normalize(text).split() if len(w) >= 3 and w not in STOP]


def _grams(s):
    s = f"  {clean(s)} "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def _sim(a, b):
    A, B = _grams(a), _grams(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def make_variations(text: str, hyp: str, bank, asked, k: int = 10):
    """Up to k new phrases related to a phrase the speaker found hard.

    1. each word the model got wrong, said on its own
    2. short windows (2-3 words) around the wrong words
    3. the most similar phrases from the bank (shared words and sounds)
    Anything already asked (or equal to the phrase itself) is skipped.
    """
    ref_words = normalize(text).split()
    hyp_words = set(normalize(hyp).split())
    bad = [i for i, w in enumerate(ref_words) if w not in hyp_words] or list(range(len(ref_words)))
    seen = {clean(a) for a in asked} | {clean(text)}
    out = []

    def add(t, why):
        c = clean(t)
        if c and c not in seen and len(out) < k:
            seen.add(c)
            out.append({"text": t, "why": why})

    if len(ref_words) > 1:
        for i in bad:
            add(ref_words[i], "a word that was hard")
        for i in bad:
            for n in (2, 3):
                for s in range(max(0, i - n + 1), min(i, len(ref_words) - n) + 1):
                    add(" ".join(ref_words[s:s + n]), "a short piece of it")
    ranked = sorted(bank, key=lambda b: -(_sim(text, b["text"]) + 0.5 * len(set(content_words(text)) & set(content_words(b["text"])))))
    for b in ranked:
        if len(out) >= k:
            break
        add(b["text"], "sounds similar")
    return out[:k]
