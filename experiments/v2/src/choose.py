"""Use only development metrics. Among similar candidates, prefer a smaller table."""

import json, shutil
from pathlib import Path

records = list(map(json.loads, Path("fit.jsonl").read_text().splitlines()))
best = [
    max(
        (r for r in records if r["groups"] == g and r["step"] > 0),
        key=lambda r: r["score"],
    )
    for g in [0, 1, 8]
]
candidates = [r for r in best if r["groups"] and r["swap_distance"] > 0.0001]
if not candidates:
    raise RuntimeError("No order-sensitive model")
leader = max(r["score"] for r in candidates)
selected = min(
    (r for r in candidates if r["score"] >= leader - 0.002), key=lambda x: x["groups"]
)
shutil.copyfile("group%d.safetensors" % selected["groups"], "selected.safetensors")
json.dump({"best": best, "selected": selected}, open("choice.json", "w"), indent=2)
print("selected", selected)
