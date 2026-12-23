import torch
from safetensors import safe_open
from transformers import AutoTokenizer, EmbeddingGemma2Config, EmbeddingGemma2TextModel

torch.set_num_threads(1)
tok = AutoTokenizer.from_pretrained("ref", local_files_only=True)
cfg = EmbeddingGemma2Config.from_pretrained("ref").text_config
model = EmbeddingGemma2TextModel(cfg)
with safe_open("ref/model.safetensors", framework="pt") as f:
    state = {
        k.split(".", 1)[1]: f.get_tensor(k)
        for k in f.keys()
        if k.startswith("language_model.")
    }
model.load_state_dict(state, assign=True, strict=True)
model = model.float().cuda().eval()
print(sum(p.numel() for p in model.parameters()), tok("sample"))
