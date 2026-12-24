"""
=============================================================================
CAVIS — POTHOLE DETECTION AND SIZE CONSOLE
=============================================================================
Features:
  - Main Panel Drag-and-Drop Image & IMU Uploader (No Taskbar Upload)
  - 100% Softcoded Dynamic Paths (Zero Hardcoded Drive Letters)
  - Distance, width and length from the camera settings
  - Summary picture (.PNG) and report (.JSON) exports

Depth and severity are not shown, because they cannot be told from one photo.
=============================================================================
"""

import sys
import json
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ── 100% SOFTCODED PROJECT PATHS ──
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "unified_pothole_pipeline" / "models"
OUTPUTS_DIR = PROJECT_ROOT / "unified_pothole_pipeline" / "outputs"
REPORTS_DIR = PROJECT_ROOT / "unified_pothole_pipeline" / "reports"
UPLOADS_DIR = APP_DIR / "assets" / "uploads"
CSS_FILE = APP_DIR / "assets" / "skeuobrutalism.css"

# Ensure runtime directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Link backend
BACKEND_FILES = (PROJECT_ROOT / "road_geometry.py",
                 PROJECT_ROOT / "unified_pothole_pipeline" / "scripts" / "unified_pipeline.py")
for folder in (str(path.parent) for path in BACKEND_FILES):
    if folder not in sys.path:
        sys.path.insert(0, folder)

# After an update, a running server reads the new app.py but can keep the old backend
# in memory, and the two then disagree. Load the backend again when its files change.
backend_version = tuple(path.stat().st_mtime_ns for path in BACKEND_FILES)
if getattr(sys.modules.get("unified_pipeline"), "loaded_version", None) != backend_version:
    for path in BACKEND_FILES:
        sys.modules.pop(path.stem, None)
import unified_pipeline
unified_pipeline.loaded_version = backend_version
from unified_pipeline import UnifiedPotholePipeline
from road_geometry import FOV_H_RAD, H_CAM, Camera

# Page Setup
WEAK_CONFIDENCE = 0.25   # YOLO's own default cut-off; the app starts lower, at 0.15

st.set_page_config(
    page_title="CAVIS | Cavity Assessment via Vision, Inertial and Segmentation",
    page_icon="🕳️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load High-Contrast Skeuobrutalism CSS
if CSS_FILE.exists():
    with open(CSS_FILE, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

@st.cache_resource(max_entries=1)
def load_backend(version):
    return UnifiedPotholePipeline(pipeline_root=str(PROJECT_ROOT / "unified_pothole_pipeline"))

pipeline = load_backend(backend_version)

# ── PERSISTENT SESSION STATE ──
if "active_image_path" not in st.session_state:
    st.session_state.active_image_path = None
if "last_analyzed_key" not in st.session_state:
    st.session_state.last_analyzed_key = None
if "audit_results" not in st.session_state:
    st.session_state.audit_results = None
if "potholes_data" not in st.session_state:
    st.session_state.potholes_data = []
if "selected_pothole_idx" not in st.session_state:
    st.session_state.selected_pothole_idx = 0
if "sensor_acc_z" not in st.session_state:
    st.session_state.sensor_acc_z = None

# ── SKEUOBRUTALIST MASTER BANNER ──
st.markdown("""
<div class="skeuo-header-box">
    <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap;">
        <div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span class="screw"></span>
                <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; font-weight: 900; letter-spacing: 1px; color: #0d0d0d;">
                    POTHOLE DETECTION AND SIZE FROM ROAD PHOTOS
                </span>
                <span class="screw"></span>
            </div>
            <h1 class="brand-title">CAVIS | Cavity Assessment via Vision, Inertial and Segmentation</h1>
            <div class="brand-subtitle">► DETECTION • WIDTH AND LENGTH • SHOCK WAVEFORMS</div>
        </div>
        <div style="margin-top: 10px; display: flex; gap: 8px; flex-wrap: wrap;">
            <span class="tactical-badge badge-yellow"><span class="badge-led" style="background:#0d0d0d;"></span> SIZE ESTIMATE</span>
            <span class="tactical-badge badge-green"><span class="badge-led" style="background:#00e676;"></span> RESEARCH PROTOTYPE</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR CONTROLS (TUNING & HARDWARE SENSORS ONLY — NO UPLOAD IN TASKBAR) ──
st.sidebar.markdown("""
<div style="border-bottom: 3.5px solid #0d0d0d; padding-bottom: 8px; margin-bottom: 12px;">
    <span style="font-family: 'Space Grotesk', sans-serif; font-size: 1.15rem; font-weight: 900; color: #050505;">🎛️ HARDWARE CONTROLS</span>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("#### 🎯 CAVITY DETECTION")
yolo_conf_slider = st.sidebar.slider(
    "YOLOv8 CONFIDENCE THRESHOLD",
    min_value=0.05, max_value=0.60, value=0.15, step=0.02,
    help="Adjust detection sensitivity. Lower catches subtle depressions; higher targets prominent craters."
)
fallback_adaptive = st.sidebar.checkbox(
    "ANALYSE DARKEST AREA IF NOTHING IS DETECTED",
    value=False,
    help="For close-up photos you already know show a pothole. The largest dark area is analysed even though the detector did not recognise it, so shadows and patches will be reported too."
)

st.sidebar.markdown("---")
st.sidebar.markdown("#### 📐 YOUR CAMERA")
st.sidebar.caption("Distance, width and length depend on these. Set them to match the camera that took the photo.")
camera_height = st.sidebar.number_input(
    "CAMERA HEIGHT ABOVE THE ROAD (M)", min_value=0.30, max_value=4.00, value=H_CAM, step=0.05,
    help="Measure from the road to the lens. Sizes grow in step with this number: 10% too high gives sizes 10% too big."
)
camera_tilt = st.sidebar.slider(
    "CAMERA TILT (DEGREES DOWN)", min_value=-20, max_value=60, value=4, step=1,
    help="0 looks straight ahead and a negative number looks up. If the horizon is visible in the photo, change this until the drawn line sits on it."
)
camera_fov = st.sidebar.slider(
    "LENS FIELD OF VIEW (DEGREES, SIDE TO SIDE)", min_value=30, max_value=130, value=round(np.degrees(FOV_H_RAD)), step=1,
    help="From the camera's specifications. Many phones are near 70 and many dashcams are wider. Cropped photos cover less."
)
camera_is_real = st.sidebar.checkbox(
    "THESE MATCH THE CAMERA THAT TOOK THE PHOTO", value=False,
    help="Leave this off if you are not sure. Sizes are then marked as a guess."
)
camera = Camera(camera_height, focal_norm=0.5 / np.tan(np.radians(camera_fov) / 2), tilt_deg=float(camera_tilt))

st.sidebar.markdown("---")
st.sidebar.markdown("#### ⚡ SENSOR TELEMETRIC TUNING")
st.sidebar.caption("Used only for the demonstration waveform in tab 4. These sliders do not change detection or size.")
speed_kmh = st.sidebar.slider("VEHICLE SPEED (KM/H)", min_value=10.0, max_value=85.0, value=42.0, step=1.0)
speed_mps = speed_kmh / 3.6
shock_g = st.sidebar.slider("DYNAMIC SHOCK AMPLITUDE (g)", min_value=0.20, max_value=2.50, value=0.95, step=0.05)

# ── MAIN SCREEN: INPUT SOURCE & IMAGE SELECTION (DIRECT ON MAIN PANEL) ──
with st.container(border=True):
    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 3px solid #0d0d0d; padding-bottom: 8px; margin-bottom: 14px;">
        <span style="font-family: 'Space Grotesk', sans-serif; font-size: 1.25rem; font-weight: 900; color: #050505;">
            📷 ROAD FEED INPUT SELECTION (MAIN CONSOLE)
        </span>
        <span class="screw"></span>
    </div>
    """, unsafe_allow_html=True)
    
    col_mode1, col_mode2 = st.columns([1.0, 1.0])
    with col_mode1:
        input_type = st.radio(
            "CHOOSE INPUT METHOD",
            ["📤 UPLOAD YOUR OWN ROAD PHOTO", "🖼️ SELECT PRE-INDEXED BENCHMARK SCENE"],
            horizontal=True
        )
        
    target_img_path = None
    file_key = ""
    
    if input_type == "📤 UPLOAD YOUR OWN ROAD PHOTO":
        col_up_img, col_up_imu = st.columns([1.3, 1.0])
        with col_up_img:
            user_img = st.file_uploader(
                "SELECT OR DRAG & DROP ROAD IMAGE (JPG / PNG / JPEG)",
                type=["jpg", "jpeg", "png"],
                help="Upload any dashcam, smartphone, or road cavity photo."
            )
        with col_up_imu:
            user_imu = st.file_uploader(
                "OPTIONAL: SENSOR CSV (ACCELEROMETER Z)",
                type=["csv"],
                help="Upload CSV with accelerometer readings, or leave empty to see a demonstration waveform."
            )
            
        if user_img is not None:
            save_dest = UPLOADS_DIR / user_img.name
            with open(save_dest, "wb") as f:
                f.write(user_img.getbuffer())
            target_img_path = str(save_dest)
            file_key = f"{user_img.name}_{user_img.size}"
            
            if user_imu is not None:
                try:
                    df_imu = pd.read_csv(user_imu)
                    z_col = [c for c in df_imu.columns if "z" in c.lower() or "acc" in c.lower()]
                    if z_col:
                        st.session_state.sensor_acc_z = df_imu[z_col[0]].values[:40]
                        st.success(f"Custom IMU Telemetry Loaded: {len(st.session_state.sensor_acc_z)} samples")
                except Exception as e:
                    st.warning(f"The file could not be read, so a demonstration waveform is used: {e}")
        else:
            # Fallback benchmark frame if no file uploaded yet
            bench_imgs = (sorted(glob.glob(str(DATA_DIR / "pothole_detector_dataset" / "images" / "test" / "*.jpg"))) or sorted(glob.glob(str(APP_DIR / "samples" / "*.jpg"))))
            if bench_imgs:
                target_img_path = bench_imgs[1] # India_000173.jpg with 4 distinct potholes
                file_key = f"default_{Path(target_img_path).name}"
            st.info("👆 Upload your own road image above or select a benchmark scene. (Currently previewing benchmark frame below)")
            
    else: # Pre-indexed benchmark
        bench_imgs = (sorted(glob.glob(str(DATA_DIR / "pothole_detector_dataset" / "images" / "test" / "*.jpg"))) or sorted(glob.glob(str(APP_DIR / "samples" / "*.jpg"))))
        if not bench_imgs:
            bench_imgs = sorted(glob.glob(str(DATA_DIR / "dashcam_data" / "**" / "*.jpg"), recursive=True))
        
        bench_names = [Path(p).name for p in bench_imgs[:40]]
        picked_name = st.selectbox("CHOOSE BENCHMARK ROAD SCENE", bench_names, index=1)
        target_img_path = [p for p in bench_imgs if Path(p).name == picked_name][0]
        file_key = f"bench_{picked_name}"

    st.session_state.active_image_path = target_img_path

# ── PREPARE DYNAMIC ACCELEROMETER STREAM ──
t_pts = np.linspace(-1.0, 1.0, 40)
if st.session_state.sensor_acc_z is not None and len(st.session_state.sensor_acc_z) >= 5:
    acc_z = np.array(st.session_state.sensor_acc_z)
    shock_is_simulated = False
else:
    shock_is_simulated = True
    acc_z = -0.42 * shock_g * np.exp(-((t_pts + 0.1)**2) / 0.02) + 0.68 * shock_g * np.exp(-((t_pts - 0.1)**2) / 0.015) + np.random.normal(0, 0.02, len(t_pts))

# ── AUDIT TRIGGER MECHANISM ──
current_state_key = f"{file_key}_{yolo_conf_slider}_{fallback_adaptive}_{speed_kmh}_{shock_g}_{camera}"
needs_execution = (st.session_state.last_analyzed_key != current_state_key)

col_bar1, col_bar2 = st.columns([3.0, 1.2])
with col_bar1:
    if target_img_path and Path(target_img_path).exists():
        st.markdown(f"""
        <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.92rem; font-weight: 800; color: #0d0d0d; padding: 6px 0;">
            ACTIVE TARGET FILE: <span style="background: #ffe600; padding: 4px 10px; border: 2.5px solid #0d0d0d; border-radius: 4px;">
                {Path(target_img_path).name}
            </span>
        </div>
        """, unsafe_allow_html=True)
with col_bar2:
    force_run = st.button("🚀 EXECUTE FULL MULTIMODAL AUDIT", width="stretch")

if (needs_execution or force_run) and target_img_path and Path(target_img_path).exists():
    with st.spinner("Looking for potholes and working out their size..."):
        audit_res = pipeline.run_scene_inference(
            target_img_path,
            sensor_acc_z=acc_z,
            speed_mps=speed_mps,
            fs=20.0,
            output_prefix=f"audit_{Path(target_img_path).stem}",
            conf_thresh=yolo_conf_slider,
            fallback_to_cavity=fallback_adaptive,
            shock_is_simulated=shock_is_simulated,
            camera=camera
        )
        st.session_state.audit_results = audit_res
        st.session_state.last_analyzed_key = current_state_key
        st.session_state.selected_pothole_idx = 0
        
        rep_p = audit_res.get("report_path")
        if rep_p and Path(rep_p).exists():
            with open(rep_p, "r", encoding="utf-8") as f:
                st.session_state.potholes_data = json.load(f)
        else:
            st.session_state.potholes_data = []

potholes = st.session_state.potholes_data
num_potholes = len(potholes)

# ── MASTER TAB NAVIGATION ──
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🛰️ [1] FULL SCENE & SUMMARY",
    "📏 [2] ALL POTHOLES",
    "🎨 [3] MULTI-SPECTRAL SEGMENTATION",
    "📈 [4] SENSOR KINEMATICS & DYNAMICS",
    "📋 [5] REPORT"
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: FULL SCENE & SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    if num_potholes > 0:
        det_mode = st.session_state.audit_results.get("detection_mode", "yolo")
        badge_style = "badge-green" if det_mode == "yolo" else "badge-orange"
        mode_label = "YOLOv8 DETECTOR" if det_mode == "yolo" else "DARKEST AREA, NOT CONFIRMED BY DETECTOR"
        
        st.markdown(f"""
        <div style="display: flex; gap: 10px; align-items: center; margin-bottom: 12px; flex-wrap: wrap;">
            <span class="tactical-badge {badge_style}">
                <span class="badge-led"></span> DETECTIONS: {num_potholes} POTHOLE(S) IDENTIFIED
            </span>
            <span class="tactical-badge badge-yellow">
                <span class="badge-led"></span> MODE: {mode_label}
            </span>
        </div>
        """, unsafe_allow_html=True)

        if det_mode != "yolo":
            st.warning("The detector found no pothole in this image. The result below is only the largest dark area, which may be a shadow or a patch.")
        if not camera_is_real:
            st.warning("The camera settings have not been confirmed, so distance, width and length are only guesses. Set the camera height, tilt and lens in the sidebar.")
        st.info(f"Width and length are worked out from the box, a camera {camera_height:.2f} m high with a tilt of {camera_tilt} degrees down, and a flat road. Length usually reads too long, because a little spare space in the box covers a lot of road. Depth and severity cannot be told from one photo, and water can hide a deep hole. Measure the depth on site.")
        
        # Horizontal Multi-Pothole Selector
        if num_potholes > 1:
            pothole_options = [
                f"🕳️ Pothole #{p['pothole_id']} | {p['dimensions']['width_cm']:.0f} x {p['dimensions']['length_cm']:.0f} cm"
                for p in potholes
            ]
            sel_str = st.radio("SELECT POTHOLE TO INSPECT IN DETAIL", pothole_options, horizontal=True)
            st.session_state.selected_pothole_idx = pothole_options.index(sel_str)
        else:
            st.session_state.selected_pothole_idx = 0
            
        cur_pothole = potholes[st.session_state.selected_pothole_idx]
        
        # Side-by-side Input vs Master Annotated Scene
        c_raw, c_annot = st.columns(2)
        with c_raw:
            with st.container(border=True):
                st.markdown("""
                <div class="panel-header">
                    <span class="panel-title">📷 INPUT CAMERA FEED</span>
                    <span class="screw"></span>
                </div>
                """, unsafe_allow_html=True)
                if target_img_path and Path(target_img_path).exists():
                    st.image(target_img_path, caption=f"RAW FEED: {Path(target_img_path).name}", width="stretch")
                    
        with c_annot:
            with st.container(border=True):
                st.markdown("""
                <div class="panel-header">
                    <span class="panel-title">🎯 MASTER ANNOTATED SCENE</span>
                    <span class="tactical-badge badge-green">ANNOTATED</span>
                </div>
                """, unsafe_allow_html=True)
                annot_path = st.session_state.audit_results.get("annotated_scene_path")
                if annot_path and Path(annot_path).exists():
                    st.image(annot_path, caption=f"ANNOTATED SCENE ({num_potholes} REGION(S))", width="stretch")
                else:
                    st.info("Annotated scene rendering...")

        # 4 Tactical Digital Readout Tiles for selected pothole
        if not cur_pothole.get("geometry_reliable", True):
            st.warning("This box reaches too close to the horizon to be sized. Treat its length as unknown.")
        w_cm = cur_pothole["dimensions"]["width_cm"]
        l_cm = cur_pothole["dimensions"]["length_cm"]
        length_tile = f'{l_cm:.0f}<span class="unit-tag">CM</span>' if cur_pothole.get("geometry_reliable", True) else "UNKNOWN"
        size_note = "ESTIMATE" if camera_is_real else "GUESS, CAMERA NOT CONFIRMED"
        ptp_shock = cur_pothole["sensor_telemetry"]["sen_acc_ptp"]
        confidence = cur_pothole.get("confidence")
        weak_detection = confidence is None or confidence < WEAK_CONFIDENCE
        if confidence is not None and weak_detection:
            st.warning(f"Weak detection: the detector's confidence is only {confidence:.2f}. It may be a shadow, sand or a stain, so check the photo before trusting this result.")
        
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(f"""
            <div class="telemetry-tile">
                <div class="telemetry-label">WIDTH ({size_note})</div>
                <div class="telemetry-value glow-orange">{w_cm:.0f}<span class="unit-tag">CM</span></div>
            </div>
            """, unsafe_allow_html=True)
        with k2:
            st.markdown(f"""
            <div class="telemetry-tile">
                <div class="telemetry-label">LENGTH ALONG THE ROAD ({size_note})</div>
                <div class="telemetry-value glow-cyan">{length_tile}</div>
            </div>
            """, unsafe_allow_html=True)
        with k3:
            st.markdown(f"""
            <div class="telemetry-tile">
                <div class="telemetry-label">DETECTOR CONFIDENCE (0 TO 1)</div>
                <div class="telemetry-value glow-yellow">{"NONE" if confidence is None else f"{confidence:.2f}"}</div>
            </div>
            """, unsafe_allow_html=True)
        with k4:
            st.markdown(f"""
            <div class="telemetry-tile">
                <div class="telemetry-label">{"SHOCK SET BY SLIDER, NOT THIS POTHOLE" if cur_pothole.get("shock_is_simulated") else "SHOCK IN UPLOADED FILE (PtP)"}</div>
                <div class="telemetry-value glow-green">{ptp_shock:.2f}<span class="unit-tag">G</span></div>
            </div>
            """, unsafe_allow_html=True)
            
        action_text = "CHECK THE PHOTO FIRST, THIS MAY NOT BE A POTHOLE" if weak_detection else "INSPECT AND MEASURE ON SITE"
        st.markdown(f"""
        <div class="tier-alert-callout tier-alert-2">
            <div style="font-size: 2.2rem; line-height: 1;">⚠️</div>
            <div>
                <div style="font-size: 1.25rem; font-weight: 900; text-transform: uppercase; color: #050505;">
                    POTHOLE #{cur_pothole['pothole_id']} // DEPTH AND SEVERITY NOT KNOWN
                </div>
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; font-weight: 800; color: #0d0d0d; margin-top: 4px;">
                    • SUGGESTED ACTION : <b>{action_text}</b><br>
                    • Severity, repair quantities and safe driving speeds are not shown, because they need a measured depth.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Summary picture
        dash_img = cur_pothole["artifacts"].get("dashboard_png")
        if dash_img and Path(dash_img).exists():
            with st.container(border=True):
                st.markdown("""
                <div class="panel-header">
                    <span class="panel-title">📊 SUMMARY PICTURE</span>
                    <span class="tactical-badge badge-orange">ALL STAGES</span>
                </div>
                """, unsafe_allow_html=True)
                st.image(dash_img, caption=f"SUMMARY — POTHOLE #{cur_pothole['pothole_id']}", width="stretch")
                
                with open(dash_img, "rb") as df_file:
                    st.download_button(
                        label="💾 DOWNLOAD SUMMARY PICTURE (.PNG)",
                        data=df_file,
                        file_name=Path(dash_img).name,
                        mime="image/png",
                        width="stretch"
                    )
    else:
        st.warning("No pothole detected in this image. The detector misses some potholes, so this does not prove the road is clear. You can lower the confidence threshold in the sidebar or try another image.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: ALL POTHOLES
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    if num_potholes > 0:
        if not camera_is_real:
            st.warning("The camera settings have not been confirmed, so these distances and sizes are only guesses.")
        st.table(pd.DataFrame([{
            "Pothole": f"#{p['pothole_id']}",
            "Distance (m)": f"{p['ground_distance_m']:.2f}",
            "Width (cm)": f"{p['dimensions']['width_cm']:.0f}",
            "Length (cm)": f"{p['dimensions']['length_cm']:.0f}" if p.get("geometry_reliable", True) else "unknown",
            "Detector confidence": "none" if p.get("confidence") is None else f"{p['confidence']:.2f}",
        } for p in potholes]))
        st.caption("Depth and severity are left out because they cannot be told from one photo.")
    else:
        st.info("Run a photo to list its potholes.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: MULTI-SPECTRAL COLOR SEGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    if num_potholes > 0:
        cur_pothole = potholes[st.session_state.selected_pothole_idx]
        raw_bgr = cv2.imread(target_img_path)
        bbox = cur_pothole.get("bbox")
        if bbox is not None and raw_bgr is not None:
            im_h, im_w = raw_bgr.shape[:2]
            x1, y1, x2, y2 = bbox
            crop_bgr = raw_bgr[max(0, y1):min(im_h, y2), max(0, x1):min(im_w, x2)]
        elif raw_bgr is not None:
            crop_bgr = raw_bgr[int(raw_bgr.shape[0]*0.25):int(raw_bgr.shape[0]*0.75), int(raw_bgr.shape[1]*0.25):int(raw_bgr.shape[1]*0.75)]
        else:
            crop_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
            
        exact_mask, seg_metrics = pipeline.segment_color_cavity(crop_bgr)
        
        with st.container(border=True):
            st.markdown(f"""
            <div class="panel-header">
                <span class="panel-title">🎨 MULTI-SPECTRAL CIE-LAB / HSV EXACT CONTOUR SEGMENTATION — POTHOLE #{cur_pothole['pothole_id']}</span>
                <span class="tactical-badge badge-cyan">OPENCV 5.1</span>
            </div>
            """, unsafe_allow_html=True)
            
            q1, q2, q3, q4 = st.columns(4)
            with q1:
                st.image(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), caption="1. OPTICAL CAVITY CROP", width="stretch")
            with q2:
                lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
                l_chan = lab[:, :, 0]
                st.image(l_chan, caption="2. CIE-LAB L-CHANNEL (DARKNESS)", width="stretch")
            with q3:
                st.image(exact_mask, caption="3. OTSU CAVITY MASK", width="stretch")
            with q4:
                seg_overlay = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                green_mask = np.zeros_like(seg_overlay)
                green_mask[exact_mask > 0] = [0, 230, 118]
                blended = cv2.addWeighted(seg_overlay, 0.70, green_mask, 0.30, 0)
                st.image(blended, caption="4. NEON-GREEN FRACTURE OVERLAY", width="stretch")
                
            st.markdown("#### 🔬 SEGMENTATION MORPHOLOGY & SURFACE DESCRIPTORS")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("CAVITY FILL RATIO", f"{cur_pothole['segmentation']['seg_fill_ratio']*100:.1f} %")
            s2.metric("SHADOW CONTRAST", f"{cur_pothole['segmentation']['seg_shadow_contrast']:.2f}x")
            s3.metric("CONTOUR CIRCULARITY", f"{cur_pothole['segmentation']['seg_circularity']:.3f}")
            s4.metric("EDGE PIXEL DENSITY", f"{cur_pothole['segmentation']['seg_edge_density']*100:.1f} %")
    else:
        st.info("Execute a scan to view multi-spectral segmentation.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: SENSOR KINEMATICS & DYNAMICS
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    with st.container(border=True):
        st.markdown("""
        <div class="panel-header">
            <span class="panel-title">📈 SHOCK WAVEFORM</span>
            <span class="tactical-badge badge-green">SHOCK WINDOW</span>
        </div>
        """, unsafe_allow_html=True)
        
        if shock_is_simulated:
            st.warning("Demonstration only. This waveform is drawn from the shock slider, not recorded at this pothole.")

        col_w1, col_w2 = st.columns([1.5, 1.0])
        with col_w1:
            fig_wave = go.Figure()
            fig_wave.add_trace(go.Scatter(
                x=t_pts, y=acc_z,
                mode='lines',
                line=dict(color='#ff5500', width=3.5),
                name='Vertical Shock Az (g)'
            ))
            fig_wave.add_hline(y=0.0, line_dash="dash", line_color="#555555")
            if num_potholes > 0:
                cur_pothole = potholes[st.session_state.selected_pothole_idx]
                ptp = cur_pothole["sensor_telemetry"]["sen_acc_ptp"]
                fig_wave.add_trace(go.Scatter(
                    x=[0.0], y=[ptp * 0.45],
                    mode='markers+text',
                    marker=dict(color='#00e676', size=14, line=dict(color='#0d0d0d', width=2)),
                    text=[f"SHOCK SPIKE: {ptp:.2f}g"],
                    textposition="top center",
                    textfont=dict(family="JetBrains Mono", size=11, color="#050505"),
                    name='Impact Trigger'
                ))
            fig_wave.update_layout(
                title=dict(
                    text=f"Chassis Acceleration Response at {speed_kmh:.1f} km/h (fs = 20 Hz)",
                    font=dict(family="Space Grotesk", size=14, color="#050505")
                ),
                xaxis=dict(
                    title=dict(text="Time Window (seconds)", font=dict(color="#050505")),
                    tickfont=dict(color="#050505")
                ),
                yaxis=dict(
                    title=dict(text="Acceleration Az (g)", font=dict(color="#050505")),
                    tickfont=dict(color="#050505")
                ),
                margin=dict(l=20, r=20, b=20, t=35),
                paper_bgcolor="#ffffff",
                plot_bgcolor="#faf9f6",
                font=dict(family="Space Grotesk"),
                height=400
            )
            st.plotly_chart(fig_wave, width="stretch")

        with col_w2:
            st.markdown("#### ⚡ SENSOR TELEMETRIC BREAKDOWN")
            if num_potholes > 0:
                cur_pothole = potholes[st.session_state.selected_pothole_idx]
                st.markdown(f"""
                - **Target**: `Pothole #{cur_pothole['pothole_id']}`
                - **Peak-to-Peak Shock**: `{cur_pothole['sensor_telemetry']['sen_acc_ptp']:.2f} g`
                - **RMS Acceleration**: `{cur_pothole['sensor_telemetry']['sen_acc_rms']:.2f} g`
                - **RMS Jerk Rate**: `{cur_pothole['sensor_telemetry']['sen_rms_jerk']:.2f} g/s`
                - **Vehicle Speed**: `{speed_kmh:.1f} km/h ({speed_mps:.2f} m/s)`
                """)
            else:
                st.info("Execute scan to populate telemetric shock metrics.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5: REPORT
# ─────────────────────────────────────────────────────────────────────────────
with tab5:
    with st.container(border=True):
        st.markdown("""
        <div class="panel-header">
            <span class="panel-title">📋 REPORT (JSON)</span>
        </div>
        """, unsafe_allow_html=True)
        
        if num_potholes > 0:
            st.json(potholes)
            rep_path = st.session_state.audit_results.get("report_path")
            if rep_path and Path(rep_path).exists():
                with open(rep_path, "rb") as jf:
                    st.download_button(
                        label="💾 DOWNLOAD COMPLETE AUDIT REPORT (.JSON)",
                        data=jf,
                        file_name=Path(rep_path).name,
                        mime="application/json",
                        width="stretch"
                    )
        else:
            st.info("No audit manifest generated yet.")

# ── AUTO-BOOTSTRAP RUNNER (ALLOWS RUNNING `python app.py` DIRECTLY) ──
if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is None:
        import sys
        from streamlit.web import cli as stcli
        print("⚡ Bootstrapping Streamlit Web Server on http://localhost:8501 ...")
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--server.port=8501"]
        sys.exit(stcli.main())

