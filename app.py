"""Streamlit Dashboard — Real-Time Riverine Plastic Waste Monitoring & Alerts.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CLASS_NAMES, PROJECT_ROOT, SEVERITY_HEX
from src.logger import EventCSVLogger, events_to_records
from src.pipeline import RiverinePlasticPipeline

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "data" / "sample_videos"

st.set_page_config(
    page_title="Riverine Plastic Waste Monitor",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark-clean accent styling for KPI cards and status pill
st.markdown(
    """
    <style>
    .status-banner {
        padding: 0.75rem 1.1rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.05rem;
        text-align: center;
        color: #0b1220;
        margin-bottom: 0.75rem;
        letter-spacing: 0.03em;
    }
    .alert-box {
        padding: 0.65rem 1rem;
        border-radius: 8px;
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid #ef4444;
        color: #fecaca;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def discover_models() -> List[Path]:
    """Find .pt, .onnx, and *_openvino_model directories inside models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    found: List[Path] = []
    for p in sorted(MODELS_DIR.iterdir()):
        if p.is_file() and p.suffix in {".pt", ".onnx"}:
            found.append(p)
        elif p.is_dir() and p.name.endswith("_openvino_model"):
            found.append(p)
    return found


def discover_samples() -> List[Path]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})


@st.cache_resource(show_spinner="Loading YOLOv8 + ByteTrack model...")
def load_pipeline_cached(
    model_path: str,
    conf: float,
    iou: float,
    imgsz: int,
    use_clahe: bool,
    clip_limit: float,
    tile_grid: int,
    orientation: str,
    position: float,
    direction: str,
    px_per_meter: float,
    low_thr: float,
    mod_thr: float,
    sev_thr: float,
) -> RiverinePlasticPipeline:
    return RiverinePlasticPipeline(
        model_path=model_path,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        use_clahe=use_clahe,
        clahe_clip_limit=clip_limit,
        clahe_tile_grid=tile_grid,
        tripwire_orientation=orientation,
        tripwire_position=position,
        tripwire_direction=direction,
        px_per_meter=px_per_meter,
        severity_thresholds={"low": low_thr, "moderate": mod_thr, "severe": sev_thr},
        device="cpu",
    )


def render_category_chart(placeholder, class_counts: dict, chart_key: str) -> None:
    df = pd.DataFrame(
        [{"Category": k.capitalize(), "Count": v} for k, v in class_counts.items()]
    )
    fig = px.bar(
        df,
        x="Category",
        y="Count",
        color="Category",
        text="Count",
        color_discrete_map={
            "Bottle": "#00beff",
            "Bag": "#3cdc5a",
            "Wrapper": "#ffc800",
            "Thermocol": "#eb6ef0",
        },
        height=270,
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title=None,
        yaxis_title="Items Crossed",
    )
    fig.update_traces(textposition="outside")
    placeholder.plotly_chart(fig, use_container_width=True, key=f"{chart_key}_{uuid.uuid4().hex[:8]}")


def main() -> None:
    st.title("🌊 Riverine Plastic Waste Monitoring Dashboard")
    st.caption(
        "CLAHE Glare Suppression · YOLOv8n 4-Class Detection (`bottle`, `bag`, `wrapper`, `thermocol`) · "
        "ByteTrack MOT · Virtual Tripwire & Severity Alerts"
    )

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("Model & Source")
        models = discover_models()
        if models:
            model_labels = [m.name for m in models]
            sel_idx = st.selectbox(
                "Weights in models/",
                range(len(models)),
                format_func=lambda i: model_labels[i],
                help="Export best.pt to ONNX/OpenVINO for >25 FPS on standard CPUs.",
            )
            selected_model = str(models[sel_idx])
        else:
            st.warning("No model found in `models/`. Place `best.pt` or `best.onnx` inside `models/`.")
            selected_model = st.text_input("Custom model path", value=str(MODELS_DIR / "best.pt"))

        source_mode = st.radio("Video Source", ["Upload Video", "Sample Video", "Webcam / RTSP"])
        uploaded_file = None
        selected_sample = None
        stream_url = ""
        if source_mode == "Upload Video":
            uploaded_file = st.file_uploader("Upload river video", type=["mp4", "avi", "mov", "mkv"])
        elif source_mode == "Sample Video":
            samples = discover_samples()
            if samples:
                selected_sample = st.selectbox("Choose sample", samples, format_func=lambda p: p.name)
            else:
                st.info("No videos in `data/sample_videos/`. Upload one above.")
        else:
            stream_url = st.text_input("Camera index (0) or RTSP URL", value="0")

        st.divider()
        st.header("Detection & CLAHE")
        conf = st.slider("Confidence threshold", 0.10, 0.90, 0.30, 0.05)
        iou = st.slider("NMS IoU threshold", 0.20, 0.85, 0.45, 0.05)
        imgsz = st.selectbox("Inference size", [416, 512, 640], index=2)
        use_clahe = st.checkbox("Enable CLAHE glare suppression", value=True)
        show_clahe_cmp = st.checkbox("Show Raw vs CLAHE preview", value=False, disabled=not use_clahe)
        clip_limit = st.slider("CLAHE clipLimit", 1.0, 5.0, 2.0, 0.5, disabled=not use_clahe)
        tile_grid = st.slider("CLAHE tileGridSize", 4, 16, 8, 2, disabled=not use_clahe)

        st.divider()
        st.header("Virtual Tripwire & Velocity")
        orientation = st.radio("Orientation", ["horizontal", "vertical"], horizontal=True)
        position = st.slider("Tripwire position", 0.10, 0.90, 0.55, 0.05)
        dir_opts = ["any", "down", "up"] if orientation == "horizontal" else ["any", "right", "left"]
        direction = st.selectbox("Count direction", dir_opts)
        px_per_meter = st.number_input("Scale (pixels / meter)", min_value=10.0, max_value=2000.0, value=120.0, step=10.0)
        show_trails = st.checkbox("Draw motion trails", value=True)

        st.divider()
        st.header("Influx Alert Thresholds (items/min)")
        low_thr = st.number_input("Low ≥", min_value=0.5, value=1.0, step=0.5)
        mod_thr = st.number_input("Moderate ≥", min_value=1.0, value=6.0, step=1.0)
        sev_thr = st.number_input("Severe ≥", min_value=2.0, value=15.0, step=1.0)

        save_video = st.checkbox("Save annotated output MP4", value=True)
        max_frames = st.number_input("Max frames (0 = full video)", min_value=0, value=0, step=50)

    # ---------------- Main Layout ----------------
    col_vid, col_stats = st.columns([2.2, 1.0], gap="large")
    with col_vid:
        status_ph = st.empty()
        alert_ph = st.empty()
        frame_ph = st.empty()
        clahe_ph = st.empty()
        progress_ph = st.empty()

    with col_stats:
        k1, k2 = st.columns(2)
        total_ph = k1.empty()
        fps_ph = k2.empty()
        k3, k4 = st.columns(2)
        rate_ph = k3.empty()
        speed_ph = k4.empty()
        st.subheader("Category Breakdown")
        chart_ph = st.empty()
        st.subheader("Recent Crossings")
        table_ph = st.empty()

    # Initial placeholders
    total_ph.metric("Total Items", 0)
    fps_ph.metric("Live FPS", "0.0")
    rate_ph.metric("Influx Rate", "0.0 /min")
    speed_ph.metric("Avg Flow Speed", "0.00 m/s")
    status_ph.markdown(
        f'<div class="status-banner" style="background:{SEVERITY_HEX["Clean"]};">WATERWAY STATUS: CLEAN</div>',
        unsafe_allow_html=True,
    )

    run_btn = st.button("▶ Start Real-Time Monitoring", type="primary", use_container_width=True)
    stop_hint = st.caption("Tip: Reload or press Stop in Streamlit's top-right toolbar to halt live webcam/RTSP streams.")

    if not run_btn:
        # Show last finished run downloads if available
        if "last_csv_path" in st.session_state and Path(st.session_state["last_csv_path"]).exists():
            st.success("Previous run completed — downloads ready below.")
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "⬇ Download CSV Log",
                    data=Path(st.session_state["last_csv_path"]).read_bytes(),
                    file_name=Path(st.session_state["last_csv_path"]).name,
                    mime="text/csv",
                    use_container_width=True,
                )
            if "last_video_path" in st.session_state and Path(st.session_state["last_video_path"]).exists():
                with d2:
                    st.download_button(
                        "⬇ Download Annotated MP4",
                        data=Path(st.session_state["last_video_path"]).read_bytes(),
                        file_name=Path(st.session_state["last_video_path"]).name,
                        mime="video/mp4",
                        use_container_width=True,
                    )
        return

    # Validate model path
    if not Path(selected_model).exists():
        st.error(
            f"Model file not found: `{selected_model}`. "
            "Run `notebooks/train_yolov8_colab.ipynb` on Google Colab T4, download `best.pt` (and/or `best.onnx`), "
            "and place it inside the `models/` directory."
        )
        return

    # Resolve video source
    temp_input_path = None
    if source_mode == "Upload Video":
        if uploaded_file is None:
            st.warning("Please upload a river video file first.")
            return
        suffix = Path(uploaded_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            temp_input_path = tmp.name
        cap_source = temp_input_path
    elif source_mode == "Sample Video":
        if selected_sample is None:
            st.warning("No sample video selected.")
            return
        cap_source = str(selected_sample)
    else:
        cap_source = int(stream_url) if stream_url.strip().isdigit() else stream_url.strip()

    pipeline = load_pipeline_cached(
        model_path=selected_model,
        conf=conf,
        iou=iou,
        imgsz=int(imgsz),
        use_clahe=use_clahe,
        clip_limit=clip_limit,
        tile_grid=tile_grid,
        orientation=orientation,
        position=position,
        direction=direction,
        px_per_meter=float(px_per_meter),
        low_thr=float(low_thr),
        mod_thr=float(mod_thr),
        sev_thr=float(sev_thr),
    )
    pipeline.reset()

    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        st.error(f"Could not open video source: `{cap_source}`")
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    is_live = isinstance(cap_source, int) or str(cap_source).startswith(("rtsp://", "http://", "https://"))

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUTS_DIR / f"counts_{stamp}.csv"
    video_out_path = OUTPUTS_DIR / f"annotated_{stamp}.mp4" if save_video else None
    writer = None

    csv_logger = EventCSVLogger(csv_path)
    frame_idx = 0
    wall_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if max_frames > 0 and frame_idx > max_frames:
                break

            video_t = (time.perf_counter() - wall_start) if is_live else (frame_idx / src_fps)
            res = pipeline.process_frame(
                frame,
                video_time_s=video_t,
                show_trails=show_trails,
                return_clahe_comparison=show_clahe_cmp,
            )

            if res.new_events:
                csv_logger.log(res.new_events)

            if writer is None and video_out_path is not None:
                h, w = res.annotated_bgr.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(video_out_path), fourcc, src_fps, (w, h))
            if writer is not None:
                writer.write(res.annotated_bgr)

            # Throttle UI redraw slightly on fast streams while keeping every frame processed
            should_draw = (frame_idx == 1) or (frame_idx % 2 == 0) or bool(res.new_events)
            if should_draw:
                frame_ph.image(
                    cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True,
                )
                if show_clahe_cmp and res.clahe_comparison_bgr is not None:
                    clahe_ph.image(
                        cv2.cvtColor(res.clahe_comparison_bgr, cv2.COLOR_BGR2RGB),
                        caption="Left: Raw Frame · Right: CLAHE Enhanced (LAB L-channel)",
                        channels="RGB",
                        use_container_width=True,
                    )

                sev_color = SEVERITY_HEX.get(res.severity, "#22c55e")
                status_ph.markdown(
                    f'<div class="status-banner" style="background:{sev_color};">'
                    f'WATERWAY STATUS: {res.severity.upper()} INFLUX</div>',
                    unsafe_allow_html=True,
                )
                if res.severity == "Severe":
                    alert_ph.markdown(
                        f'<div class="alert-box">🚨 HIGH INFLOW WARNING: {res.influx_per_min:.1f} items/min '
                        f'detected! Dispatch river-barrier interception team.</div>',
                        unsafe_allow_html=True,
                    )
                elif res.severity == "Moderate":
                    alert_ph.warning(
                        f"⚠ Moderate plastic influx ({res.influx_per_min:.1f} items/min). Monitor barrier load."
                    )
                else:
                    alert_ph.empty()

                total_ph.metric("Total Items", res.total_count)
                fps_ph.metric("Live FPS", f"{res.fps:.1f}")
                rate_ph.metric("Influx Rate", f"{res.influx_per_min:.1f} /min")
                speed_ph.metric("Avg Flow Speed", f"{res.avg_speed_m_s:.2f} m/s")

                if res.new_events or frame_idx == 2:
                    render_category_chart(chart_ph, res.class_counts, chart_key=f"cat_chart_{frame_idx}")
                    recent = events_to_records(pipeline.tripwire.events[-8:][::-1])
                    if recent:
                        table_ph.dataframe(
                            pd.DataFrame(recent)[["track_id", "class_name", "confidence", "speed_m_s", "severity"]],
                            use_container_width=True,
                            hide_index=True,
                            key=f"recent_tbl_{frame_idx}",
                        )

                if total_frames > 0:
                    limit = min(total_frames, int(max_frames)) if max_frames > 0 else total_frames
                    progress_ph.progress(min(1.0, frame_idx / max(1, limit)))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        csv_logger.close()
        if temp_input_path and Path(temp_input_path).exists():
            try:
                Path(temp_input_path).unlink()
            except OSError:
                pass

    # Final chart & download buttons
    render_category_chart(
        chart_ph,
        {c: int(pipeline.tripwire.class_counts.get(c, 0)) for c in pipeline.class_names},
        chart_key="cat_chart_final",
    )
    recent_all = events_to_records(pipeline.tripwire.events)
    if recent_all:
        table_ph.dataframe(
            pd.DataFrame(recent_all[::-1])[["track_id", "class_name", "confidence", "speed_m_s", "severity"]],
            use_container_width=True,
            hide_index=True,
            key="recent_tbl_final",
        )

    st.session_state["last_csv_path"] = str(csv_path)
    if video_out_path and video_out_path.exists():
        st.session_state["last_video_path"] = str(video_out_path)

    st.success(
        f"Processing complete! Processed {frame_idx} frames · "
        f"Counted **{pipeline.tripwire.total_count}** unique plastic items · "
        f"Avg FPS: **{pipeline._ema_fps:.1f}**"
    )
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇ Download CSV Log",
            data=csv_path.read_bytes(),
            file_name=csv_path.name,
            mime="text/csv",
            use_container_width=True,
        )
    if video_out_path and video_out_path.exists():
        with d2:
            st.download_button(
                "⬇ Download Annotated MP4",
                data=video_out_path.read_bytes(),
                file_name=video_out_path.name,
                mime="video/mp4",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
