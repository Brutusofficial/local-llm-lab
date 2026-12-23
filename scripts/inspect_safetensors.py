import json, struct, glob, os
from collections import defaultdict

d = os.path.expanduser("~/llm-lab/models/qwen35-2b-orijinal")
total = 0
groups = defaultdict(int)
examples = []

for f in sorted(glob.glob(d + "/*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]   # ilk 8 byte: başlığın uzunluğu
        header = json.loads(fh.read(n))           # başlık: matris isimleri ve boyutları
    for name, info in header.items():
        if name == "__metadata__":
            continue
        count = 1
        for s in info["shape"]:
            count *= s
        total += count
        if ".layers.0." in name and "visual" not in name:
            examples.append((name, info["shape"], info["dtype"]))
        if "visual" in name or "vision" in name: g = "görsel kısım (vision)"
        elif "embed" in name: g = "embedding"
        elif "lm_head" in name: g = "çıkış (lm_head)"
        elif "mlp" in name: g = "MLP"
        elif "attn" in name: g = "attention / deltanet"
        else: g = "diğer (norm vb.)"
        groups[g] += count

print("--- 0. katmandaki matrisler ---")
for name, shape, dtype in examples:
    print(f"{name:70s} {str(shape):18s} {dtype}")

print("\n--- Parametreler nerede? ---")
for g, c in sorted(groups.items(), key=lambda x: -x[1]):
    print(f"{g:25s} {c/1e6:9.1f} M  (%{100*c/total:.1f})")
print(f"{'TOPLAM':25s} {total/1e9:9.2f} milyar")
