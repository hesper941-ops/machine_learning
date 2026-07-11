import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
from e2e_config import USER_BY_VIDEO

parser = argparse.ArgumentParser()
parser.add_argument("--cache-dir", required=True)
parser.add_argument("--modality", required=True, choices=["imu", "gesture", "audio", "text", "scene"])
parser.add_argument("--noise-ratio", type=float, required=True, help="For example, 0.2 means 20% Gaussian noise.")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

cache = Path(args.cache_dir)
modality = args.modality
noise_ratio = float(args.noise_ratio)
rng = np.random.default_rng(args.seed)

user_counts = Counter()
changed = 0
skipped = 0
std_values = []

for sp in sorted(cache.glob("*/source.json")):
    with open(sp, "r", encoding="utf-8") as f:
        src = json.load(f)

    video_name = src.get("video_name")
    user = USER_BY_VIDEO.get(video_name, "unknown")
    user_counts[user] += 1

    p = sp.parent / f"{modality}.npy"
    if not p.exists():
        skipped += 1
        continue

    arr = np.load(p, allow_pickle=True)
    if not np.issubdtype(arr.dtype, np.number):
        skipped += 1
        continue

    arr_f = arr.astype(np.float32, copy=False)
    std = float(np.std(arr_f))
    sigma = noise_ratio * std
    if sigma > 0:
        noise = rng.normal(loc=0.0, scale=sigma, size=arr_f.shape).astype(np.float32)
        out = arr_f + noise
    else:
        out = arr_f.copy()

    np.save(p, out)
    changed += 1
    std_values.append(std)

print("modality:", modality)
print("noise_ratio:", noise_ratio)
print("sample counts:", dict(user_counts))
print("changed:", changed)
print("skipped:", skipped)
if std_values:
    print("feature_std_mean:", float(np.mean(std_values)))
    print("feature_std_min:", float(np.min(std_values)))
    print("feature_std_max:", float(np.max(std_values)))
