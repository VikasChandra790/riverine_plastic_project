"""Helper to download verified public riverine/plastic YOLO datasets into data/raw/.

All datasets below were verified on Roboflow Universe & Kaggle to cover our 4 target classes:
    0: bottle | 1: bag | 2: wrapper | 3: thermocol (styrofoam)

Supports:
1. Roboflow Universe (requires free ROBOFLOW_API_KEY env var).
   Automatically falls back to the latest available version if the pinned version differs.
2. Kaggle Datasets (requires KAGGLE_USERNAME + KAGGLE_KEY or ~/.kaggle/kaggle.json).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Verified Kaggle river dataset (2,400 images: bottle, plastic-bag, grass/branch/leaf negatives)
DEFAULT_KAGGLE_DATASETS = [
    "zhiaun/river-floating-trash-datasets",
]

# Verified Roboflow Universe datasets: (workspace, project, preferred_version_or_None)
# None = automatically download the latest published version via proj.versions()
DEFAULT_ROBOFLOW_PROJECTS = [
    # 1. Real river floating plastic (2,824 imgs: plastic_bottle, plastic_bag, plastic_package)
    ("floatplasticwasteriver", "float-plastic-waste-river", None),
    # 2. Real river trash (415 imgs: plastic-bottle, plastic-bag, plastic-wrapper-sachet)
    ("trash-sj", "river-trash", None),
    # 3. Real river trash with styrofoam (2,070 imgs: styrofoam)
    ("waste-river-pr", "trash-detection-project-3d8kj", 12),
    # 4. All 4 classes (2,394 imgs: Plastic Bottle, Plastic Bag, Plastic Wrapper, Styrofoam)
    ("technological-institute-of-the-philippines", "yolov7-trash-dataset", None),
    # 5. Official Roboflow 100-VL TACO (1,381 imgs: Clear plastic bottle, Single-use carrier bag, Plastic film, Other plastic wrapper, Styrofoam piece)
    ("rf100-vl", "taco-trash-annotations-in-context-dtyly-awiq", None),
    # 6. Dedicated styrofoam/thermocol (1,095 imgs, v3 polygons auto-converted to bboxes by prepare_dataset.py)
    ("school2-iqyyf", "styrofoam-l0ihw", 3),
    # 7. Exact Thermocol class (4,878 imgs; generic 'Plastic' class is auto-dropped by class_mapping.yaml)
    ("dark-mqa4m", "waste-segregation-3ykjs", None),
]


def download_kaggle(slug: str, out_dir: Path) -> None:
    target = out_dir / slug.replace("/", "__")
    target.mkdir(parents=True, exist_ok=True)
    print(f"\n[Kaggle] Downloading {slug} -> {target}")
    cmd = [
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", slug, "-p", str(target), "--unzip",
    ]
    subprocess.run(cmd, check=True)


def _pick_version(project, preferred: Optional[int]):
    """Return preferred version if present, else pick the highest available version number."""
    if preferred is not None:
        try:
            return project.version(preferred)
        except Exception:
            pass
    versions = project.versions()
    if not versions:
        raise RuntimeError(f"No exported versions published for project {project.id}")
    # Roboflow Version objects expose .version (str or int)
    def _vnum(v) -> int:
        try:
            return int(str(v.version).split("/")[-1])
        except ValueError:
            return 0
    return max(versions, key=_vnum)


def download_roboflow(
    workspace: str,
    project: str,
    version: Optional[int],
    api_key: str,
    out_dir: Path,
) -> None:
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    ver_obj = _pick_version(proj, version)
    ver_num = str(ver_obj.version).split("/")[-1]
    target = out_dir / f"rf_{workspace}_{project}_v{ver_num}"
    if target.exists() and any(target.iterdir()):
        print(f"[Roboflow] Already present: {target.name}")
        return
    target.mkdir(parents=True, exist_ok=True)
    print(f"\n[Roboflow] Downloading {workspace}/{project} (v{ver_num}) -> {target}")
    ver_obj.download("yolov8", location=str(target))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download verified public datasets into data/raw/.")
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--kaggle", nargs="*", default=[], help="Extra Kaggle dataset slugs (owner/dataset).")
    parser.add_argument("--roboflow", nargs="*", default=[],
                        help="Extra Roboflow specs as workspace/project/version (or workspace/project).")
    parser.add_argument("--use-defaults", action="store_true",
                        help="Download all 7 verified Roboflow + 1 Kaggle dataset.")
    parser.add_argument("--skip-kaggle", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kaggle_list = list(args.kaggle)
    rf_list = []
    for spec in args.roboflow:
        parts = spec.split("/")
        if len(parts) == 2:
            rf_list.append((parts[0], parts[1], None))
        elif len(parts) == 3:
            rf_list.append((parts[0], parts[1], int(parts[2])))
        else:
            raise ValueError(f"Invalid --roboflow spec '{spec}'. Use workspace/project or workspace/project/version.")

    if args.use_defaults:
        if not args.skip_kaggle:
            kaggle_list.extend(DEFAULT_KAGGLE_DATASETS)
        rf_list.extend(DEFAULT_ROBOFLOW_PROJECTS)

    if not kaggle_list and not rf_list:
        print("Nothing requested. Recommended command:")
        print("  ROBOFLOW_API_KEY=... python scripts/download_datasets.py --use-defaults")
        return

    for slug in kaggle_list:
        try:
            download_kaggle(slug, args.out_dir)
        except Exception as exc:
            print(f"[WARN] Kaggle download failed for {slug}: {exc}")

    rf_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    if rf_list:
        if not rf_key:
            print("[WARN] Set ROBOFLOW_API_KEY to download Roboflow Universe datasets.")
        else:
            for w, p, v in rf_list:
                try:
                    download_roboflow(w, p, v, rf_key, args.out_dir)
                except Exception as exc:
                    print(f"[WARN] Roboflow download failed for {w}/{p}: {exc}")


if __name__ == "__main__":
    main()
