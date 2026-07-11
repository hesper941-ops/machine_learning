import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from e2e_config import USER_BY_VIDEO

MODALITIES = ["imu", "gesture", "audio", "text", "scene"]

parser = argparse.ArgumentParser()
parser.add_argument("--cache-dir", required=True)
parser.add_argument("--missing-k", type=int, choices=[1, 2], required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--manifest", default=None)
args = parser.parse_args()

cache = Path(args.cache_dir)
missing_k = args.missing_k
rng = random.Random(args.seed)

if missing_k == 1:
    options = [(m,) for m in MODALITIES]
else:
    options = list(combinations(MODALITIES, 2))

samples_by_user = defaultdict(list)

for sp in sorted(cache.glob("*/source.json")):
    with open(sp, "r", encoding="utf-8") as f:
        src = json.load(f)

    video_name = src.get("video_name")
    user = USER_BY_VIDEO.get(video_name, "unknown")
    samples_by_user[user].append((sp, video_name))

def balanced_assign(n, options, rng):
    q, r = divmod(n, len(options))

    assign_list = []
    for opt in options:
        assign_list.extend([opt] * q)

    extra = list(options)
    rng.shuffle(extra)
    assign_list.extend(extra[:r])

    rng.shuffle(assign_list)
    return assign_list

manifest_rows = []
sample_counts = Counter()
option_counts_by_user = defaultdict(Counter)
changed = defaultdict(Counter)
skipped = defaultdict(Counter)

for user in sorted(samples_by_user):
    user_samples = samples_by_user[user]
    assignments = balanced_assign(len(user_samples), options, rng)

    for (sp, video_name), miss_modalities in zip(user_samples, assignments):
        sample_counts[user] += 1
        miss_key = "+".join(miss_modalities)
        option_counts_by_user[user][miss_key] += 1

        for modality in miss_modalities:
            p = sp.parent / f"{modality}.npy"
            if not p.exists():
                skipped[modality][user] += 1
                continue

            arr = np.load(p, allow_pickle=True)
            np.save(p, np.zeros_like(arr))
            changed[modality][user] += 1

        manifest_rows.append({
            "sample_dir": sp.parent.name,
            "video_name": video_name,
            "user": user,
            "missing_modalities": miss_key,
        })

zero_check = defaultdict(Counter)

for row in manifest_rows:
    sample_dir = row["sample_dir"]
    user = row["user"]
    miss_modalities = row["missing_modalities"].split("+")
    sample_path = cache / sample_dir

    for modality in miss_modalities:
        p = sample_path / f"{modality}.npy"
        if not p.exists():
            continue
        arr = np.load(p, allow_pickle=True)
        if np.count_nonzero(arr) == 0:
            zero_check[modality][user] += 1

if args.manifest:
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_dir", "video_name", "user", "missing_modalities"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

print("random_missing_k:", missing_k)
print("seed:", args.seed)
print("modalities:", MODALITIES)
print("sample counts:", dict(sample_counts))
print("option counts by user:", {u: dict(c) for u, c in option_counts_by_user.items()})
print("changed:", {m: dict(c) for m, c in changed.items()})
print("skipped:", {m: dict(c) for m, c in skipped.items()})
print("zero_check:", {m: dict(c) for m, c in zero_check.items()})
if args.manifest:
    print("manifest:", args.manifest)
