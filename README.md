# Riverine Plastic Waste Detection, Classification & Tracking

Real-time computer vision pipeline for detecting, classifying, tracking, and counting floating riverine plastic waste across **4 categories** — **`bottle`**, **`bag`**, **`wrapper`**, and **`thermocol`** — designed for automated interception systems on standard multi-core CPUs.

## Architecture

```text
River / Drain Video ──► LAB-Space CLAHE Glare Suppression
                    ──► Fine-Tuned YOLOv8n (4 classes: bottle, bag, wrapper, thermocol)
                    ──► ByteTrack MOT (tuned track_buffer=60 for partial submersion)
                    ──► Directional Virtual Tripwire (1 count / persistent track ID + velocity)
                    ──► Streamlit Dashboard + Severity Alerts (Clean / Low / Moderate / Severe)
                    ──► Annotated MP4 + Crash-Safe CSV Event Log
```

## Model Results (Final 80-Epoch YOLOv8n, CLAHE Enabled)

Evaluated on the held-out **test split** after 80 epochs of training on a free Google Colab T4 GPU (`imgsz=640`, `batch=16`, `close_mosaic=10`):

### Overall Test-Set Metrics (Epoch 57 vs. Final Epoch 80)

| Metric | Epoch 57 | **Final (Epoch 80)** | Change |
| :--- | :---: | :---: | :---: |
| **Precision** | `85.75%` | **`86.40%`** | `+0.65%` |
| **Recall** | `70.07%` | **`71.38%`** | `+1.31%` |
| **F1-Score** | `77.12%` | **`78.18%`** | `+1.06%` |
| **`mAP@0.5`** | `76.56%` | **`77.19%`** | `+0.63%` |
| **`mAP@0.5:95`** | `61.26%` | **`61.71%`** | `+0.45%` |

### Per-Class Test Performance (Final Epoch 80)

| Class | `mAP@0.5` | `mAP@0.5:95` | Notes |
| :--- | :---: | :---: | :--- |
| **`wrapper`** | **`86.40%`** | `69.10%` | Exceeds `85%` target |
| **`bag`** | **`82.94%`** | **`70.52%`** | Strongest bounding-box localization |
| **`bottle`** | **`80.88%`** | `55.13%` | Strong detection; transparent edges shift box bounds slightly |
| **`thermocol`** | `58.54%` | `52.11%` | Primary bottleneck (white-foam/glare confusion & domain gap) |

- **Top-3 classes average (`bottle`, `bag`, `wrapper`):** **`83.41%` `mAP@0.5`**
- **Error analysis:** `thermocol`'s `mAP@0.5:95` (`52.11%`) is close to its `mAP@0.5` (`58.54%`), indicating that detected boxes are tight and well-localized, while overall score is limited by **missed detections / recall** under water foam, sun glare, and indoor-to-river domain shift.
- **Recommended inference setting:** Use `conf = 0.25` with **CLAHE ON** in the dashboard — since Precision is high (`86.40%`), lowering confidence recovers more faint/submerged debris and `thermocol` fragments.

### Model Footprint & Export Formats

| Format | Size | Architecture Details |
| :--- | :---: | :--- |
| PyTorch (`best.pt`) | `18.2 MB` | 73 fused layers, 3,133,436 params, 8.6 GFLOPs |
| ONNX (`best.onnx`) | `12.2 MB` | Opset 18, `onnxslim`-optimized for CPU inference |
| OpenVINO (`best_openvino_model/`) | `12.3 MB` | Recommended for fastest Intel CPU inference |

### Class Scope & Taxonomy

- **`bottle`** — plastic water/drink/PET/HDPE bottles and jugs.
- **`bag`** — polythene bags, single-use carrier bags, garbage bags, and thin plastic film.
- **`wrapper`** — food/snack/chips wrappers, sachets, pouches, and thin flexible plastic packaging.
- **`thermocol`** — thermocol/styrofoam/EPS pieces, foam food containers, foam cups, and trays.
- Non-plastic items (`glass`, `metal`, `paper`, `cardboard`, `branch`, `leaf`, `grass`) and rigid non-foam plastic containers (hard tubs/jars) are excluded from the current 4-class scope.

## Project Structure

```text
riverine_plastic_project/
├── configs/
│   ├── bytetrack_river.yaml        # River-tuned ByteTrack (track_buffer=60)
│   ├── class_mapping.yaml          # Canonical 4-class alias map (Roboflow/Kaggle/Mendeley)
│   └── settings.yaml               # CLAHE, detector, tripwire, velocity, severity defaults
├── notebooks/
│   ├── train_yolov8_colab.ipynb    # Google Colab free T4 GPU training & export notebook
│   └── train_yolov8_kaggle.ipynb   # Kaggle free GPU (T4 x2 / P100) fallback notebook
├── scripts/
│   ├── download_datasets.py        # Optional Kaggle/Roboflow API download helper
│   ├── prepare_dataset.py          # Merge, remap, polygon→bbox, balance, CLAHE, 70/20/10 split
│   ├── evaluate_and_benchmark.py   # Precision/Recall/F1/mAP, CPU FPS benchmark, counting error %
│   └── make_demo_video.py          # Generates synthetic river video for smoke testing
├── src/
│   ├── config.py                   # YAML loader & color/severity constants
│   ├── preprocessor.py             # LAB-luminance CLAHE + raw vs enhanced preview
│   ├── tripwire.py                 # Directional virtual tripwire, velocity, severity grading
│   ├── logger.py                   # Real-time CSV event logger
│   ├── visualizer.py               # Boxes, persistent IDs, trails, glowing tripwire, HUD
│   └── pipeline.py                 # End-to-end RiverinePlasticPipeline
├── app.py                          # Interactive Streamlit monitoring dashboard
├── run_cli.py                      # Headless CLI video / webcam / RTSP runner
├── requirements.txt
└── README.md
```

## Datasets Used

All **7 verified Roboflow Universe datasets** (+ 1 optional Kaggle river dataset) are pre-configured in both notebooks and `scripts/download_datasets.py`:

| # | Dataset | Images | License | Mapped Classes |
| :--- | :--- | :---: | :---: | :--- |
| 1 | `floatplasticwasteriver/float-plastic-waste-river` *(river)* | 2,824 | CC BY 4.0 | `plastic_bottle`, `plastic_bag`, `plastic_package`→`wrapper` |
| 2 | `trash-sj/river-trash` *(river)* | 415 | CC BY 4.0 | `plastic-bottle`, `plastic-bag`, `plastic-wrapper-sachet` |
| 3 | `waste-river-pr/trash-detection-project-3d8kj` *(river)* | 2,070 | CC BY 4.0 | `styrofoam`→`thermocol` |
| 4 | `technological-institute-of-the-philippines/yolov7-trash-dataset` | 2,394 | CC BY 4.0 | All 4 (`Plastic Bottle`, `Plastic Bag`, `Plastic Wrapper`, `Styrofoam`) |
| 5 | `rf100-vl/taco-trash-annotations-in-context-dtyly-awiq` *(TACO)* | 1,381 | MIT | All 4 (`Clear plastic bottle`, `Single-use carrier bag`/`Plastic film`, `Other plastic wrapper`, `Styrofoam piece`) |
| 6 | `school2-iqyyf/styrofoam-l0ihw` *(polygons auto-converted)* | 1,095 | CC BY 4.0 | `styrofoam`→`thermocol` |
| 7 | `dark-mqa4m/waste-segregation-3ykjs` | 4,878 | CC BY 4.0 | `Thermocol`→`thermocol` *(generic `Plastic` safely dropped)* |
| + | Optional Kaggle: `zhiaun/river-floating-trash-datasets` *(river)* | 2,400 | Public | `bottle`, `plastic-bag`, `grass`/`branch`/`leaf` negatives |

## End-to-End Quickstart

### 1. Train on Free Cloud GPU (Colab or Kaggle)
1. Upload `notebooks/train_yolov8_colab.ipynb` to [Google Colab](https://colab.research.google.com/) (**Runtime → Change runtime type → T4 GPU**) — or `notebooks/train_yolov8_kaggle.ipynb` to Kaggle (**Settings → Accelerator → GPU T4 x2 / P100**, **Internet → On**).
2. In **Step 3**, paste your free **Roboflow Private API Key** (`https://app.roboflow.com/settings/api`).
3. Run all cells. At the end, the notebook exports and packages **`riverine_model_bundle.zip`** containing `best.pt`, `best.onnx`, `best_openvino_model/`, `eval_summary.json`, `class_distribution.png`, and `clahe_before_after.png`.
4. Extract `best.pt`, `best.onnx`, and `best_openvino_model/` into **`models/`**.

> **Important:** Because the model is trained with `APPLY_CLAHE = True`, keep **Enable CLAHE glare suppression** ON during inference so train and inference preprocessing match.

### 2. Local Setup (CPU Inference & Streamlit Dashboard)
> **Windows tip:** Keep this project folder **outside OneDrive** (e.g., `C:\riverine_plastic_project`), because `.venv` + PyTorch/OpenVINO take ~2.5–4 GB.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Launch the Streamlit Monitoring Dashboard
```bash
streamlit run app.py
```
- Select `best_openvino_model` (Intel CPUs) or `best.onnx` for fastest CPU FPS.
- Set **Confidence threshold** to **`0.25`** for the best precision/recall balance.
- Upload a river video, pick a file from `data/sample_videos/`, or enter `0` / an `rtsp://...` URL.
- Toggle **Show Raw vs CLAHE preview** to demonstrate glare suppression.
- Download the **CSV Log** and **Annotated MP4** once processing finishes.

### 4. Headless CLI Mode (Batch / Backup Demo)
```bash
python run_cli.py --model models/best.onnx --source data/sample_videos/river.mp4 --conf 0.25
```
Saves `outputs/annotated_*.mp4`, `outputs/counts_*.csv`, and `outputs/summary_*.json`.

### 5. CPU FPS & Counting Error Benchmark
```bash
python scripts/evaluate_and_benchmark.py \
    --models models/best.pt models/best.onnx models/best_openvino_model \
    --video data/sample_videos/river.mp4 \
    --ground-truth-count 24
```
*(Add `--data data/merged/data.yaml` if running validation locally; on Windows replace `\` with `^`.)* Saves `outputs/benchmark_report.json`.

### 6. Optional: Local Dataset Merge (without Colab)
Drop extracted YOLO datasets into `data/raw/`, then run:
```bash
python scripts/prepare_dataset.py --balance-train --apply-clahe
```
Outputs `data/merged/data.yaml`, `dataset_summary.json`, and `class_distribution.png`.

## KPI Status vs. Project Targets

| Metric | Target | Achieved / Status |
| :--- | :--- | :--- |
| Precision | — | **`86.40%`** |
| Recall | — | **`71.38%`** |
| F1-Score | — | **`78.18%`** |
| Detection Accuracy (`mAP@0.5`) | ≥ 85% across 4 classes | **`77.19%`** overall (**`83.41%`** avg on `bottle`/`bag`/`wrapper`; **`86.40%`** on `wrapper`) |
| Localization (`mAP@0.5:95`) | — | **`61.71%`** |
| CPU Inference Speed | > 25 FPS | Measure locally via `scripts/evaluate_and_benchmark.py` (use ONNX / OpenVINO) |
| Counting Error vs. Manual Tally | < 5% | Measure locally via `scripts/evaluate_and_benchmark.py` |
| Severity Output | Clean / Low / Moderate / Severe influx | Implemented in Streamlit dashboard & CLI |

## Future Improvements
- Collect and annotate **300–500 site-specific riverine `thermocol` images** (with foam and sun glare) to close the gap between `thermocol` (`58.54%`) and the other three classes (`80.88%–86.40%`).
- Expand taxonomy with a 5th `container` class for rigid non-foam plastic tubs/cups/takeout boxes.
- Validate end-to-end deployment on edge hardware (e.g., Raspberry Pi / Jetson Nano) mounted at river barriers or drainage culverts.
