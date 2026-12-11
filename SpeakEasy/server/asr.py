"""Whisper + LoRA wrapper: transcribe with the default or personal adapter, and do
small LoRA updates on the personal adapter.

default  = your trained model, never changed (adapter "default", or the plain/merged
           model with adapters switched off when you give no --adapter)
personal = a copy of that adapter that learns from the current speaker
"""
import io, os, random, threading
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import (LoraConfig, PeftModel, get_peft_model,
                  get_peft_model_state_dict, set_peft_model_state_dict)

from wer import clean

SR = 16000
# your training LoRA settings (adapter_config.json)
LORA = dict(r=64, lora_alpha=128, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])


def decode_audio(data: bytes):
    """WAV/FLAC/OGG bytes -> mono float32 at 16 kHz."""
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(x, dtype=np.float32)


def load_audio(path):
    with open(path, "rb") as f:
        return decode_audio(f.read())


class ASR:
    def __init__(self, model_id="openai/whisper-small.en", adapter=None, processor_dir=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.RLock()
        self.proc = WhisperProcessor.from_pretrained(processor_dir or model_id)
        base = WhisperForConditionalGeneration.from_pretrained(model_id)
        self.has_default_adapter = bool(adapter)
        if adapter:
            m = PeftModel.from_pretrained(base, adapter, adapter_name="default")
            m.load_adapter(adapter, adapter_name="personal", is_trainable=True)
        else:
            m = get_peft_model(base, LoraConfig(**LORA), adapter_name="personal")
        self.model = m.to(self.device).eval()
        self.init_state = self._state()
        self.active_session = None

    # ---- adapter state -------------------------------------------------
    def _state(self):
        return {k: v.detach().cpu().clone() for k, v in
                get_peft_model_state_dict(self.model, adapter_name="personal").items()}

    def set_state(self, sd):
        set_peft_model_state_dict(self.model, sd, adapter_name="personal")

    def use_session(self, sid, state=None):
        """Make the 'personal' adapter hold this session's weights."""
        with self.lock:
            if self.active_session != sid:
                self.set_state(state if state is not None else self.init_state)
                self.active_session = sid

    # ---- inference -----------------------------------------------------
    @torch.no_grad()
    def transcribe(self, audio, which="default", max_new_tokens=96):
        with self.lock:
            feats = self.proc.feature_extractor(audio, sampling_rate=SR, return_tensors="pt").input_features.to(self.device)
            self.model.eval()
            if which == "personal":
                self.model.set_adapter("personal")
                ids = self.model.generate(input_features=feats, max_new_tokens=max_new_tokens)
            elif self.has_default_adapter:
                self.model.set_adapter("default")
                ids = self.model.generate(input_features=feats, max_new_tokens=max_new_tokens)
                self.model.set_adapter("personal")
            else:
                with self.model.disable_adapter():
                    ids = self.model.generate(input_features=feats, max_new_tokens=max_new_tokens)
            return self.proc.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()

    # ---- training ------------------------------------------------------
    def _batch(self, items):
        feats = self.proc.feature_extractor([a for a, _ in items], sampling_rate=SR, return_tensors="pt").input_features
        tok = self.proc.tokenizer
        seqs = [tok(clean(t)).input_ids for _, t in items]
        start = self.model.config.decoder_start_token_id
        seqs = [s[1:] if s and s[0] == start else s for s in seqs]
        L = max(len(s) for s in seqs)
        labels = torch.full((len(seqs), L), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            labels[i, :len(s)] = torch.tensor(s)
        return feats.to(self.device), labels.to(self.device)

    def update(self, personal, replay=(), focus=(), steps=12, lr=1e-4, batch=4, seed=0):
        """A few LoRA steps on the personal adapter.

        personal: [(audio, text)] this speaker's takes   focus: [(audio, text)] current phrase (oversampled)
        replay:   [(audio, text)] default-model data mixed in so the adapter does not forget
        Returns the mean loss.
        """
        rng = random.Random(seed)
        with self.lock:
            self.model.set_adapter("personal")
            params = [p for n, p in self.model.named_parameters() if "lora_" in n and ".personal." in n]
            for p in params:
                p.requires_grad_(True)
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
            self.model.train()
            losses = []
            for _ in range(steps):
                items = []
                for _ in range(batch):
                    r = rng.random()
                    if focus and r < 0.4:
                        items.append(rng.choice(focus))
                    elif personal and (r < 0.8 or not replay):
                        items.append(rng.choice(personal))
                    elif replay:
                        items.append(rng.choice(replay))
                    elif focus:
                        items.append(rng.choice(focus))
                if not items:
                    break
                x, y = self._batch(items)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    loss = self.model(input_features=x, labels=y).loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(float(loss.detach()))
            self.model.eval()
            return float(np.mean(losses)) if losses else None

    def save_adapter(self, path):
        with self.lock:
            self.model.save_pretrained(path, selected_adapters=["personal"])
            sub = os.path.join(path, "personal")   # PEFT writes a sub-folder per adapter; flatten it
            if os.path.isdir(sub):
                import shutil
                for f in os.listdir(sub):
                    shutil.move(os.path.join(sub, f), os.path.join(path, f))
                os.rmdir(sub)
