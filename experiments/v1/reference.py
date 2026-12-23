from bench import evaluate
import torch, os
from transformers import EmbeddingGemma2TextModel, EmbeddingGemma2Config, AutoTokenizer
from safetensors import safe_open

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
prompts = {
    "sts": "task: sentence similarity | query: ",
    "q": "task: search result | query: ",
    "d": "title: none | text: ",
}


@torch.inference_mode()
def encode(texts, task):
    out = []
    for i in range(0, len(texts), 48):
        x = tok(
            [prompts[task] + s for s in texts[i : i + 48]],
            truncation=True,
            max_length=64,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        mask = x["attention_mask"]
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            t = model(input_ids=x["input_ids"], attention_mask=mask).last_hidden_state
        z = (t.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        if not torch.isfinite(z).all():
            print("repeat in fp32", task, i)
            t = model(input_ids=x["input_ids"], attention_mask=mask).last_hidden_state
            z = (t.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        out.append(z.cpu())
    print(task, len(texts), torch.cuda.max_memory_allocated() / 1e6)
    return torch.cat(out).numpy()


evaluate(encode, [768, 192, 128], "reference64")
