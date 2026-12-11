"""Build a TINY random Whisper (real tokenizer + feature extractor config) so the
server code can be exercised without downloading anything. Not a real model."""
import sys, os, shutil, torch
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor, GenerationConfig
from peft import LoraConfig, get_peft_model
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for f in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "generation_config.json"):
    shutil.copy(os.path.join(src, f), out)
import json
c = json.load(open(os.path.join(src, "config.json")))
c.update(d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
         encoder_ffn_dim=128, decoder_ffn_dim=128)
cfg = WhisperConfig(**{k: v for k, v in c.items() if k not in ("architectures", "transformers_version", "model_type", "dtype", "torch_dtype")})
torch.manual_seed(0)
m = WhisperForConditionalGeneration(cfg)
m.generation_config = GenerationConfig.from_pretrained(out)
m.save_pretrained(out)
# a fake "trained adapter" with your LoRA layout (small r so it is quick)
pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                    target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
pm.save_pretrained(os.path.join(out, "adapter"))
print("fixture ok", out)
