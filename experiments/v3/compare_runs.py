"""Compare a completed replay with the original release."""

import json
import sys
from pathlib import Path

from safetensors.torch import load_file


def delta(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max(delta(a[x], b[x]) for x in a)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max(delta(x, y) for x, y in zip(a, b))
    if isinstance(a, str):
        assert a == b
        return 0
    return abs(a - b)


if __name__ == "__main__":
    orig = Path(sys.argv[1] if len(sys.argv) > 1 else "..")
    checks = {}
    heads = ["retrieval", "sts", "solo_retrieval", "solo_sts"]
    for n in ["scores3", "ci3", "hybrid3", *heads]:
        k = n + ".json"
        new_json = json.loads(Path(k).read_text())
        old_json = json.loads((orig / "benchmarks" / "v3" / k).read_text())
        checks[k] = delta(new_json, old_json)
    for n in heads:
        k = n + ".safetensors"
        new, old = load_file(k), load_file(orig / "src/edgesense/weights" / k)
        assert new.keys() == old.keys()
        checks[k] = max((new[key] - old[key]).abs().max().item() for key in new)
    print(json.dumps(checks))
    Path("max_absolute_delta.json").write_text(json.dumps(checks, indent=2))
