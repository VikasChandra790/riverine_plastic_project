"""Merge, remap, validate, balance, and split YOLO datasets into 4 canonical classes.

Target classes:
    0: bottle
    1: bag
    2: wrapper
    3: thermocol

Features:
- Auto-discovers nested Roboflow / Kaggle / Mendeley YOLO dataset folders with data.yaml.
- Converts polygon segmentation labels (x1 y1 x2 y2 ...) into YOLO bbox labels automatically.
- Normalizes & remaps class names using configs/class_mapping.yaml.
- Prints an explicit mapping report (mapped / ignored / unmapped classes) so nothing is silent.
- Deduplicates images by SHA1 hash (optional).
- Stratified 70/20/10 train/val/test split ensuring rare classes appear in val & test.
- Optional train-only oversampling (--balance-train) without leaking into val/test.
- Optional LAB-luminance CLAHE preprocessing (--apply-clahe) for glare-consistent training.
- Saves data.yaml, dataset_summary.json, and class_distribution.png for the report/PPT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessor import apply_clahe_bgr

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_label(name: str) -> str:
    """Normalize class name for fuzzy-free exact alias matching."""
    text = str(name).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def load_mapping_config(path: Path) -> Tuple[Dict[int, str], Dict[str, int], List[str]]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    target_classes = {int(k): str(v) for k, v in cfg["target_classes"].items()}
    name_to_id = {v: k for k, v in target_classes.items()}

    alias_to_id: Dict[str, int] = {}
    for canonical, aliases in cfg["aliases"].items():
        cid = name_to_id[canonical]
        alias_to_id[normalize_label(canonical)] = cid
        for alias in aliases:
            alias_to_id[normalize_label(alias)] = cid

    ignore_patterns = [normalize_label(p) for p in cfg.get("ignore_patterns", [])]
    return target_classes, alias_to_id, ignore_patterns


def match_class_name(
    raw_name: str, alias_to_id: Dict[str, int], ignore_patterns: Sequence[str]
) -> Tuple[Optional[int], str]:
    """Return (target_class_id_or_None, status_string)."""
    norm = normalize_label(raw_name)
    if not norm:
        return None, "ignored_empty"

    # 1. Exact alias hit
    if norm in alias_to_id:
        return alias_to_id[norm], "mapped_exact"

    # 2. Check explicit ignores first so e.g. "glass_bottle" isn't mapped to plastic bottle
    for pat in ignore_patterns:
        if pat in norm.split("_") or norm == pat:
            return None, "ignored_non_plastic"

    # 3. Safe substring fallbacks for specific target terms
    tokens = set(norm.split("_"))
    if tokens & {"thermocol", "thermocole", "styrofoam", "polystyrene", "eps", "foam"}:
        return 3, "mapped_rule"
    if tokens & {"wrapper", "wrappers", "sachet", "sachets", "packet", "packets"}:
        return 2, "mapped_rule"
    if tokens & {"polythene", "polybag"} or ("plastic" in tokens and "bag" in tokens):
        return 1, "mapped_rule"
    if tokens & {"bottle", "bottles"} and not (tokens & {"glass", "metal", "cap", "lid"}):
        return 0, "mapped_rule"

    return None, "unmapped"


def find_dataset_roots(raw_root: Path) -> List[Path]:
    """Find every directory under raw_root containing a data.yaml or dataset.yaml."""
    yamls = sorted(
        list(raw_root.rglob("data.yaml")) + list(raw_root.rglob("dataset.yaml"))
    )
    roots: List[Path] = []
    seen = set()
    for y in yamls:
        r = y.parent.resolve()
        if r not in seen:
            seen.add(r)
            roots.append(r)
    return roots


def read_yaml_names(yaml_path: Path) -> Dict[int, str]:
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    names = data.get("names", [])
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list):
        return {i: str(v) for i, v in enumerate(names)}
    raise ValueError(f"Unsupported 'names' format in {yaml_path}: {type(names)}")


def parse_yolo_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    """Parse standard bbox (5 cols) OR polygon segmentation (odd >= 7 cols) to YOLO bbox."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        cls_id = int(float(parts[0]))
        vals = [float(x) for x in parts[1:]]
    except ValueError:
        return None

    if len(vals) == 4:
        cx, cy, w, h = vals
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs = vals[0::2]
        ys = vals[1::2]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        w = x2 - x1
        h = y2 - y1
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
    else:
        return None

    # Convert to corner coords to clamp safely within [0, 1]
    x1 = max(0.0, min(1.0, cx - w / 2.0))
    y1 = max(0.0, min(1.0, cy - h / 2.0))
    x2 = max(0.0, min(1.0, cx + w / 2.0))
    y2 = max(0.0, min(1.0, cy + h / 2.0))
    w_clamped = x2 - x1
    h_clamped = y2 - y1
    if w_clamped <= 0.002 or h_clamped <= 0.002:
        return None
    return cls_id, x1 + w_clamped / 2.0, y1 + h_clamped / 2.0, w_clamped, h_clamped


def find_label_for_image(img_path: Path) -> Optional[Path]:
    """Locate matching YOLO label .txt file using standard directory conventions."""
    candidates = []
    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        lbl_parts = parts.copy()
        lbl_parts[idx] = "labels"
        candidates.append(Path(*lbl_parts).with_suffix(".txt"))
    candidates.append(img_path.with_suffix(".txt"))
    candidates.append(img_path.parent.parent / "labels" / img_path.with_suffix(".txt").name)
    for c in candidates:
        if c.is_file():
            return c
    return None


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_records(
    raw_root: Path,
    target_classes: Dict[int, str],
    alias_to_id: Dict[str, int],
    ignore_patterns: Sequence[str],
    deduplicate: bool = True,
    max_per_source: Optional[int] = None,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Scan all datasets under raw_root and remap annotations."""
    roots = find_dataset_roots(raw_root)
    if not roots:
        raise FileNotFoundError(
            f"No dataset containing data.yaml or dataset.yaml found under {raw_root}."
        )

    print(f"Found {len(roots)} dataset(s) under {raw_root}:")
    positives: List[dict] = []
    negatives: List[dict] = []
    audit: List[dict] = []
    seen_hashes = set()

    for root in roots:
        yaml_path = root / "data.yaml"
        if not yaml_path.exists():
            yaml_path = root / "dataset.yaml"
        src_names = read_yaml_names(yaml_path)
        id_remap: Dict[int, int] = {}
        mapping_report = {}

        for src_id, raw_name in src_names.items():
            tgt_id, status = match_class_name(raw_name, alias_to_id, ignore_patterns)
            if tgt_id is not None:
                id_remap[src_id] = tgt_id
                mapping_report[f"{src_id}:{raw_name}"] = f"-> {tgt_id}:{target_classes[tgt_id]} ({status})"
            else:
                mapping_report[f"{src_id}:{raw_name}"] = f"DROPPED ({status})"

        print(f"\n  Dataset: {root.relative_to(raw_root.parent) if raw_root.parent in root.parents else root}")
        for k, v in mapping_report.items():
            print(f"    {k}  {v}")

        audit.append({"dataset": str(root), "mapping": mapping_report})

        if not id_remap:
            print("    [WARN] No classes matched target taxonomy — skipping dataset.")
            continue

        img_files = [
            p for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if max_per_source and len(img_files) > max_per_source:
            random.shuffle(img_files)
            img_files = img_files[:max_per_source]

        ds_pos = 0
        ds_neg = 0
        for img_path in tqdm(img_files, desc=f"Scanning {root.name}", leave=False):
            if deduplicate:
                digest = sha1_file(img_path)
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)

            lbl_path = find_label_for_image(img_path)
            mapped_boxes: List[Tuple[int, float, float, float, float]] = []
            has_dropped_ambiguous = False
            if lbl_path is not None:
                for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parsed = parse_yolo_line(line)
                    if parsed is None:
                        continue
                    src_id, cx, cy, w, h = parsed
                    if src_id in id_remap:
                        mapped_boxes.append((id_remap[src_id], cx, cy, w, h))
                    else:
                        raw_dropped = normalize_label(src_names.get(src_id, ""))
                        if any(tok in raw_dropped for tok in ("plastic", "litter", "trash", "garbage", "waste", "other")):
                            has_dropped_ambiguous = True

            record = {
                "img_path": img_path,
                "source": root.name,
                "boxes": mapped_boxes,
                "classes": sorted({b[0] for b in mapped_boxes}),
            }
            if mapped_boxes:
                positives.append(record)
                ds_pos += 1
            elif not has_dropped_ambiguous:
                negatives.append(record)
                ds_neg += 1

        print(f"    Kept {ds_pos} labeled images, {ds_neg} background/negative candidates.")

    return positives, negatives, audit


def stratified_split(
    records: List[dict],
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    """Greedy stratified split that prioritizes rarest classes first."""
    rng = random.Random(seed)
    items = records.copy()
    rng.shuffle(items)

    # Count global image frequency per class
    class_freq = Counter()
    for r in items:
        for c in r["classes"]:
            class_freq[c] += 1

    # Assign each image to its rarest class for grouping
    buckets: Dict[int, List[dict]] = defaultdict(list)
    for r in items:
        if r["classes"]:
            primary = min(r["classes"], key=lambda c: class_freq[c])
        else:
            primary = -1
        buckets[primary].append(r)

    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for cls_key in sorted(buckets.keys()):
        group = buckets[cls_key]
        rng.shuffle(group)
        n = len(group)
        n_train = max(1, int(round(n * train_ratio))) if n >= 3 else n
        n_val = max(0, int(round(n * val_ratio)))
        if n >= 3 and n_train + n_val >= n:
            n_val = max(1, n - n_train - 1) if n - n_train >= 2 else n - n_train
        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])

    for k in splits:
        rng.shuffle(splits[k])
    return splits


def balance_train_split(
    train_records: List[dict],
    target_classes: Dict[int, str],
    max_oversample_factor: int = 3,
    seed: int = 42,
) -> List[dict]:
    """Oversample minority classes inside train split only (safe against leakage)."""
    rng = random.Random(seed)
    counts = Counter()
    for r in train_records:
        for b in r["boxes"]:
            counts[b[0]] += 1

    if not counts:
        return train_records

    max_count = max(counts.values())
    # Target at least 60% of the dominant class, capped by max_oversample_factor
    target_floor = int(max_count * 0.60)
    augmented = list(train_records)

    # Sort rarest first so we boost minority classes cleanly
    for cid in sorted(target_classes.keys(), key=lambda c: counts[c]):
        curr = counts[cid]
        if curr == 0 or curr >= target_floor:
            continue
        # Prefer images dominated by this minority class
        candidates = [
            r for r in train_records
            if cid in r["classes"] and len(r["classes"]) <= 2
        ]
        if not candidates:
            candidates = [r for r in train_records if cid in r["classes"]]
        if not candidates:
            continue

        added = 0
        max_add = min(target_floor - curr, curr * (max_oversample_factor - 1))
        while added < max_add:
            pick = rng.choice(candidates)
            dup = dict(pick)
            dup["dup_tag"] = f"os{cid}_{added}"
            augmented.append(dup)
            added += sum(1 for b in pick["boxes"] if b[0] == cid)
            counts[cid] += sum(1 for b in pick["boxes"] if b[0] == cid)

    rng.shuffle(augmented)
    return augmented


def write_split(
    split_name: str,
    records: List[dict],
    out_root: Path,
    apply_clahe: bool,
    clip_limit: float,
    tile_grid: int,
) -> Tuple[Counter, Counter]:
    img_dir = out_root / split_name / "images"
    lbl_dir = out_root / split_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    box_counts = Counter()
    img_counts = Counter()

    for idx, rec in enumerate(tqdm(records, desc=f"Writing {split_name}", leave=False)):
        src_path: Path = rec["img_path"]
        tag = f"_{rec['dup_tag']}" if rec.get("dup_tag") else ""
        stem = f"{rec['source']}_{idx:06d}{tag}"
        out_img = img_dir / f"{stem}{src_path.suffix.lower() if not apply_clahe else '.jpg'}"
        out_lbl = lbl_dir / f"{stem}.txt"

        if apply_clahe:
            img = cv2.imread(str(src_path))
            if img is None:
                continue
            img = apply_clahe_bgr(img, clip_limit=clip_limit, tile_grid_size=tile_grid)
            cv2.imwrite(str(out_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        else:
            shutil.copy2(src_path, out_img)

        lines = []
        for cls_id, cx, cy, w, h in rec["boxes"]:
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            box_counts[cls_id] += 1
        out_lbl.write_text("\n".join(lines), encoding="utf-8")

        for cid in rec["classes"]:
            img_counts[cid] += 1

    return box_counts, img_counts


def save_distribution_chart(
    stats: Dict[str, Dict[str, int]], target_classes: Dict[int, str], out_path: Path
) -> None:
    classes = [target_classes[i] for i in sorted(target_classes.keys())]
    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, split in enumerate(["train", "val", "test"]):
        vals = [stats[split]["boxes"].get(c, 0) for c in classes]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=split.capitalize())
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2, h, f"{int(h)}", ha="center", va="bottom", fontsize=8)

    ax.set_title("Merged Riverine Plastic Waste Dataset — Instance Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Bounding Box Instances")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in classes])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge & prepare 4-class riverine plastic YOLO dataset.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "merged")
    parser.add_argument("--mapping", type=Path, default=PROJECT_ROOT / "configs" / "class_mapping.yaml")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--keep-background-ratio", type=float, default=0.06,
                        help="Fraction of pure background/water images to retain relative to positives.")
    parser.add_argument("--balance-train", action="store_true",
                        help="Oversample minority classes in the train split only.")
    parser.add_argument("--max-oversample", type=int, default=3)
    parser.add_argument("--max-per-source", type=int, default=None)
    parser.add_argument("--apply-clahe", action="store_true",
                        help="Apply LAB-luminance CLAHE to all split images (use identically at inference).")
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--tile-grid", type=int, default=8)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    target_classes, alias_to_id, ignore_patterns = load_mapping_config(args.mapping)

    positives, negatives, audit = collect_records(
        raw_root=args.raw_dir,
        target_classes=target_classes,
        alias_to_id=alias_to_id,
        ignore_patterns=ignore_patterns,
        deduplicate=not args.no_dedup,
        max_per_source=args.max_per_source,
    )

    if not positives:
        raise RuntimeError("No labeled images matched the 4 target classes! Check mapping report above.")

    # Retain a controlled number of background negatives to reduce glare/leaf false positives
    max_bg = int(len(positives) * args.keep_background_ratio)
    if negatives and max_bg > 0:
        random.shuffle(negatives)
        chosen_neg = negatives[:max_bg]
        print(f"\nRetaining {len(chosen_neg)} background/negative images ({args.keep_background_ratio:.0%} cap).")
    else:
        chosen_neg = []

    all_records = positives + chosen_neg
    splits = stratified_split(all_records, args.train_ratio, args.val_ratio, seed=args.seed)

    if args.balance_train:
        before = len(splits["train"])
        splits["train"] = balance_train_split(
            splits["train"], target_classes, max_oversample_factor=args.max_oversample, seed=args.seed
        )
        print(f"Balanced train split: {before} -> {len(splits['train'])} images.")

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, dict] = {}
    for split_name in ["train", "val", "test"]:
        box_counts, img_counts = write_split(
            split_name=split_name,
            records=splits[split_name],
            out_root=args.out_dir,
            apply_clahe=args.apply_clahe,
            clip_limit=args.clip_limit,
            tile_grid=args.tile_grid,
        )
        stats[split_name] = {
            "num_images": len(splits[split_name]),
            "boxes": {target_classes[i]: int(box_counts.get(i, 0)) for i in sorted(target_classes)},
            "images_with_class": {target_classes[i]: int(img_counts.get(i, 0)) for i in sorted(target_classes)},
        }

    # Write YOLO data.yaml
    data_yaml = {
        "path": str(args.out_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(target_classes),
        "names": {int(k): v for k, v in sorted(target_classes.items())},
    }
    with (args.out_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    summary = {
        "clahe_applied": args.apply_clahe,
        "clahe_params": {"clip_limit": args.clip_limit, "tile_grid": args.tile_grid},
        "balanced_train": args.balance_train,
        "splits": stats,
        "sources_audit": audit,
    }
    (args.out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_distribution_chart(stats, target_classes, args.out_dir / "class_distribution.png")

    print("\n=== DATASET READY ===")
    for s in ["train", "val", "test"]:
        print(f"  {s:5s}: {stats[s]['num_images']:5d} images | boxes={stats[s]['boxes']}")
    print(f"  data.yaml        -> {args.out_dir / 'data.yaml'}")
    print(f"  distribution png -> {args.out_dir / 'class_distribution.png'}")


if __name__ == "__main__":
    main()
