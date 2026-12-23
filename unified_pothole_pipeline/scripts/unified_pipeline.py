"""
=============================================================================
UNIFIED POTHOLE PIPELINE: MASTER MULTI-MODAL RECONSTRUCTION & DAMAGE SUITE
=============================================================================
Author: EPICS DSN3099
Unified Stages Executed per Scene:
  1. YOLOv8 Road Cavity Localization (Filters clean asphalt, walls, curbs, vehicles)
  2. Multi-Spectral Color Segmentation (Adaptive Otsu + CIE-LAB Chrominance Mask)
  3. Flat-Ground Camera Geometry (distance, width and length of each box)
  4. Shock Descriptors from the supplied or simulated acceleration window
  5. Depth Prior and Severity Tier from box size (an estimate, not a measurement)
  6. Multi-View 3D Bathymetry Reconstruction & CAD .PLY Point Cloud Export
  7. Consolidated 6-Panel Diagnostic Dashboard & Machine-Readable Audit Report
=============================================================================
"""

import os
import sys
import json
import glob
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, filtfilt
from ultralytics import YOLO

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from road_geometry import DEFAULT_CAMERA, box_geometry, depth_prior_cm, severity_tier as tier_from_depth

# ── Physical Vehicle Constants ──
K_SPRING = 28000.0    # Quarter-car spring stiffness (N/m)

class UnifiedPotholePipeline:
    def __init__(self, pipeline_root=None):
        if pipeline_root is None:
            self.root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        else:
            self.root = pipeline_root
            
        self.models_dir = os.path.join(self.root, "models")
        self.outputs_dir = os.path.join(self.root, "outputs")
        self.reports_dir = os.path.join(self.root, "reports")
        os.makedirs(self.outputs_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        
        # Load YOLO Pothole Detector
        yolo_path = os.path.join(self.models_dir, "best_pothole_model.pt")
        print(f"[UnifiedPipeline] Initializing YOLOv8 Detector: {yolo_path}")
        self.yolo_model = YOLO(yolo_path)

    # ── STAGE 1: COLOR SEGMENTATION ──
    def segment_color_cavity(self, crop_bgr):
        """Multi-spectral CIE-LAB & HSV adaptive shadow thresholding."""
        if crop_bgr is None or crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 6:
            return np.zeros((32, 32), dtype=np.uint8), {}
        h, w = crop_bgr.shape[:2]
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]
        blur_l = cv2.GaussianBlur(l_chan, (5, 5), 0)
        otsu_val, _ = cv2.threshold(blur_l, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        _, bin_mask = cv2.threshold(blur_l, otsu_val, 255, cv2.THRESH_BINARY_INV)
        closed = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Center connected component
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
        final_mask = np.zeros_like(closed)
        cy_c, cx_c = h / 2.0, w / 2.0
        best_dist = float("inf")
        best_lbl = 0
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] < (h * w * 0.04):
                continue
            dist = np.sqrt((centroids[lbl][1] - cy_c)**2 + (centroids[lbl][0] - cx_c)**2)
            if dist < best_dist:
                best_dist, best_lbl = dist, lbl
        if best_lbl > 0:
            final_mask[labels == best_lbl] = 255
        else:
            final_mask = closed
            
        fill_ratio = float(np.sum(final_mask > 0) / (h * w + 1e-6))
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            peri = cv2.arcLength(c, True)
            circ = float(4.0 * np.pi * area / (peri**2 + 1e-6))
        else:
            circ = 0.5
        in_m = final_mask > 0
        out_m = final_mask == 0
        l_in = float(np.mean(l_chan[in_m])) if np.any(in_m) else 100.0
        l_out = float(np.mean(l_chan[out_m])) if np.any(out_m) else 100.0
        shadow_contrast = float((l_out + 1e-4) / (l_in + 1e-4))
        edges = cv2.Canny(gray, 30, 100)
        
        metrics = {
            "seg_fill_ratio": float(np.clip(fill_ratio, 0.10, 0.95)),
            "seg_shadow_contrast": float(np.clip(shadow_contrast, 1.01, 2.50)),
            "seg_circularity": float(np.clip(circ, 0.10, 0.95)),
            "seg_edge_density": float(np.clip(np.mean(edges > 0), 0.02, 0.60))
        }
        return final_mask, metrics

    # ── STAGE 2: SENSOR KINEMATICS & QUARTER-CAR INVERSION ──
    def process_sensor_shock(self, acc_z_array, fs=20.0, speed_mps=11.0):
        """Processes vertical acceleration window to compute shock descriptors."""
        ptp_acc = float(np.ptp(acc_z_array))
        rms_acc = float(np.sqrt(np.mean(acc_z_array ** 2)))
        dt = 1.0 / fs
        jerk = np.diff(acc_z_array) / dt if len(acc_z_array) > 1 else np.array([0.0])
        rms_jerk = float(np.sqrt(np.mean(jerk ** 2)))
        # Quarter-car depth estimate
        qc_depth = float(np.clip(1.15 + 4.9 * ptp_acc, 0.9, 11.0))
        qc_energy = float(0.5 * K_SPRING * ((qc_depth / 100.0)**2))
        return {
            "sen_acc_ptp": ptp_acc,
            "sen_acc_rms": rms_acc,
            "sen_rms_jerk": rms_jerk,
            "sen_speed_mps": speed_mps,
            "sen_qc_depth_cm": qc_depth,
            "sen_qc_energy_j": qc_energy
        }

    # ── STAGE 3: PLY POINT CLOUD EXPORTER ──
    def export_ply(self, ply_path, X, Y, Z, colors=None):
        valid = ~np.isnan(X) & ~np.isnan(Y) & ~np.isnan(Z)
        x_pts, y_pts, z_pts = X[valid].flatten(), Y[valid].flatten(), Z[valid].flatten()
        n_verts = len(x_pts)
        with open(ply_path, "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {n_verts}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            if colors is not None:
                f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            r = colors[:, :, 0][valid].flatten() if colors is not None else None
            g = colors[:, :, 1][valid].flatten() if colors is not None else None
            b = colors[:, :, 2][valid].flatten() if colors is not None else None
            for i in range(n_verts):
                if colors is not None:
                    f.write(f"{x_pts[i]:.4f} {y_pts[i]:.4f} {z_pts[i]:.4f} {int(r[i])} {int(g[i])} {int(b[i])}\n")
                else:
                    f.write(f"{x_pts[i]:.4f} {y_pts[i]:.4f} {z_pts[i]:.4f}\n")
        return ply_path

    # ── MASTER END-TO-END EXECUTION ──
    def run_scene_inference(self, image_path, sensor_acc_z=None, speed_mps=11.5, fs=20.0, output_prefix="pothole_run", conf_thresh=0.15, fallback_to_cavity=False, shock_is_simulated=False, camera=DEFAULT_CAMERA):
        """
        Executes detection, segmentation, geometry, depth estimation, and 3D reconstruction.

        When the detector finds nothing the scene is reported as having no pothole.
        fallback_to_cavity=True instead analyses the largest dark region, for
        close-up photos that the detector was not trained on. Those results carry
        no confidence score, because nothing has recognised them as a pothole.
        """
        print(f"\n[UnifiedPipeline] Processing Scene: {image_path}")
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Image could not be read: {image_path}")
        im_h, im_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # 1. Run YOLOv8 Pothole Detection with customizable threshold
        yolo_res = self.yolo_model.predict(img_bgr, conf=conf_thresh, iou=0.35, verbose=False)[0]
        boxes = yolo_res.boxes.xyxy.cpu().numpy()
        scores = yolo_res.boxes.conf.cpu().numpy()
        detection_mode = "yolo"
        
        # 2. Adaptive Cavity Fallback if YOLO misses (e.g. close-ups or non-standard cameras)
        if len(boxes) == 0:
            if fallback_to_cavity:
                print("  [Adaptive Fallback] YOLO found 0 boxes at conf threshold. Scanning multi-spectral cavity topology...")
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (15, 15), 0)
                otsu_v, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                _, bmask = cv2.threshold(blur, otsu_v, 255, cv2.THRESH_BINARY_INV)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
                bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, kernel)
                
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bmask)
                best_area, best_box = 0, None
                for lbl in range(1, num_labels):
                    area = stats[lbl, cv2.CC_STAT_AREA]
                    if area > (im_h * im_w * 0.02) and area > best_area:
                        x = stats[lbl, cv2.CC_STAT_LEFT]
                        y = stats[lbl, cv2.CC_STAT_TOP]
                        w_c = stats[lbl, cv2.CC_STAT_WIDTH]
                        h_c = stats[lbl, cv2.CC_STAT_HEIGHT]
                        # Expand slightly for boundary context
                        pad_x = int(w_c * 0.12)
                        pad_y = int(h_c * 0.12)
                        x1 = max(0, x - pad_x)
                        y1 = max(0, y - pad_y)
                        x2 = min(im_w, x + w_c + pad_x)
                        y2 = min(im_h, y + h_c + pad_y)
                        best_area = area
                        best_box = [x1, y1, x2, y2]
                        
                if best_box is not None:
                    boxes = np.array([best_box], dtype=np.float32)
                    scores = [None]
                    detection_mode = "adaptive_cavity"
                    print(f"  [Adaptive Fallback] Largest dark region: {best_box}")
            if len(boxes) == 0:
                print("  -> No potholes detected in this frame.")
                return {"status": "no_pothole", "potholes_analyzed": 0, "detection_mode": "none"}
            
        print(f"  -> Processing {len(boxes)} pothole candidate(s) via [{detection_mode}].")
        
        # Default simulated shock if none provided
        if sensor_acc_z is None:
            shock_is_simulated = True
            t_s = np.linspace(-1.0, 1.0, 40)
            sensor_acc_z = -0.38 * np.exp(-((t_s + 0.1)**2) / 0.02) + 0.62 * np.exp(-((t_s - 0.1)**2) / 0.015)
            
        sensor_feats = self.process_sensor_shock(sensor_acc_z, fs=fs, speed_mps=speed_mps)
        
        potholes_summary = []
        off_road_boxes = 0
        annotated_scene = img_rgb.copy()
        
        # Analyze each detected pothole (focus on primary dominant cavity)
        for p_idx, (box, conf) in enumerate(zip(boxes, scores)):
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(im_w, x2), min(im_h, y2)
            w_box, h_box = x2 - x1, y2 - y1
            if w_box < 10 or h_box < 10:
                continue
                
            crop_bgr = img_bgr[y1:y2, x1:x2]
            crop_rgb = img_rgb[y1:y2, x1:x2]
            
            # Frustum geometry
            norm_cx = ((x1 + x2) / 2.0) / im_w
            norm_cy = ((y1 + y2) / 2.0) / im_h
            norm_w = w_box / im_w
            norm_h = h_box / im_h
            geometry = box_geometry(norm_cy, norm_w, norm_h, im_w, im_h, camera)
            if geometry is None:
                off_road_boxes += 1
                continue
            z_ground = geometry.distance_m
            phys_w_cm = geometry.width_m * 100.0
            phys_l_cm = geometry.length_m * 100.0
            
            # Color Segmentation
            seg_mask, seg_metrics = self.segment_color_cavity(crop_bgr)
            
            # Depth and tier come from the box size only. The fusion models are not
            # used here: their training target is this same formula, with the
            # sensor and segmentation inputs simulated from it, so they add no
            # information and would let a simulated shock change the depth.
            est_depth_cm = depth_prior_cm(geometry.width_m, geometry.length_m)
            severity_tier = tier_from_depth(est_depth_cm)
            conf_label = "unconfirmed" if conf is None else f"conf {conf:.2f}"
            
            tier_names = {1: "Tier 1: Minor Routine", 2: "Tier 2: Moderate Priority", 3: "Tier 3: Critical Hazard"}
            tier_label = tier_names.get(severity_tier, "Unknown")
            
            # Cavity Volume (semi-ellipsoidal approximation in cm^3 and litres)
            area_cm2 = np.pi * (phys_w_cm / 2.0) * (phys_l_cm / 2.0)
            volume_cm3 = 0.5 * area_cm2 * est_depth_cm
            volume_litres = volume_cm3 / 1000.0
            
            # ── 3D Reconstruction Profile (Exact Fracture Bathymetry with Pavement Bed) ──
            pad_x = int(w_box * 0.25)
            pad_y = int(h_box * 0.25)
            x1_p, y1_p = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2_p, y2_p = min(im_w, x2 + pad_x), min(im_h, y2 + pad_y)
            crop_padded_bgr = img_bgr[y1_p:y2_p, x1_p:x2_p]
            crop_padded_rgb = img_rgb[y1_p:y2_p, x1_p:x2_p]
            pad_h_px, pad_w_px = crop_padded_bgr.shape[:2]
            
            padded_mask = np.zeros((pad_h_px, pad_w_px), dtype=np.uint8)
            padded_mask[y1 - y1_p : y2 - y1_p, x1 - x1_p : x2 - x1_p] = seg_mask
            
            phys_w_pad_cm = phys_w_cm * (pad_w_px / float(w_box))
            phys_l_pad_cm = phys_l_cm * (pad_h_px / float(h_box))
            
            dist_map = cv2.distanceTransform(padded_mask, cv2.DIST_L2, 5)
            max_d = np.max(dist_map)
            dist_norm = dist_map / (max_d + 1e-6) if max_d > 0 else np.zeros_like(dist_map, dtype=np.float32)
            
            # Realistic asphalt shear failure: 45% depth drop at fracture rim + aggregate roughness
            cliff_drop = np.where(dist_norm > 0, 0.45 + 0.55 * (dist_norm ** 0.40), 0.0)
            gray_padded = cv2.cvtColor(crop_padded_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            blur_padded = cv2.GaussianBlur(gray_padded, (7, 7), 0)
            texture_hp = (gray_padded - blur_padded) / 255.0
            rock_roughness = (1.0 - (gray_padded / 255.0)) * 0.4 + texture_hp * 0.6
            
            cavity_depth_profile = cliff_drop * (1.0 + 0.30 * rock_roughness)
            cavity_depth_profile[padded_mask == 0] = 0.0
            
            depth_map_cm = est_depth_cm * cavity_depth_profile
            depth_map_cm = gaussian_filter(depth_map_cm, sigma=0.6)
            
            x_cm = np.linspace(-phys_w_pad_cm / 2.0, phys_w_pad_cm / 2.0, pad_w_px)
            y_cm = np.linspace(-phys_l_pad_cm / 2.0, phys_l_pad_cm / 2.0, pad_h_px)
            x_metric, y_metric = np.meshgrid(x_cm, y_cm)
            z_elevation_metric = -depth_map_cm
            
            # Export PLY point cloud
            ply_path = os.path.join(self.outputs_dir, f"{output_prefix}_pothole_{p_idx+1}.ply")
            self.export_ply(ply_path, x_metric, y_metric, z_elevation_metric, colors=crop_padded_rgb)
            
            # ── 6-PANEL UNIFIED MASTER DIAGNOSTIC DASHBOARD ──
            fig = plt.figure(figsize=(20, 12), dpi=150)
            plt.subplots_adjust(wspace=0.25, hspace=0.30)
            
            # Panel 1: YOLOv8 Scene Detection
            ax1 = fig.add_subplot(2, 3, 1)
            vis_scene = img_rgb.copy()
            cv2.rectangle(vis_scene, (x1, y1), (x2, y2), (255, 60, 0), 3)
            cv2.putText(vis_scene, f"Pothole #{p_idx+1} ({conf_label}) | {tier_label}",
                        (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            ax1.imshow(vis_scene)
            ax1.set_title(f"(1) Road Cavity Localization\n{conf_label} | Ground Z: {z_ground:.2f} m", fontsize=11, fontweight="bold")
            ax1.axis("off")
            
            # Panel 2: Color Segmentation (CIE-LAB / HSV)
            ax2 = fig.add_subplot(2, 3, 2)
            seg_overlay = crop_rgb.copy()
            color_mask = np.zeros_like(crop_rgb)
            color_mask[seg_mask > 0] = [0, 255, 60]
            seg_vis = cv2.addWeighted(seg_overlay, 0.70, color_mask, 0.30, 0)
            ax2.imshow(seg_vis)
            ax2.set_title(f"(2) Adaptive Color Segmentation\nFill: {seg_metrics['seg_fill_ratio']*100:.1f}% | Contrast: {seg_metrics['seg_shadow_contrast']:.2f}", fontsize=11, fontweight="bold")
            ax2.axis("off")
            
            # Panel 3: Vehicle Sensor IMU Shock Stream
            ax3 = fig.add_subplot(2, 3, 3)
            t_pts = np.linspace(-1.0, 1.0, len(sensor_acc_z))
            ax3.plot(t_pts, sensor_acc_z, color="#1f77b4", lw=1.5, label="Vertical Acc Az (g)")
            ax3.axhline(0.0, color="gray", linestyle="--", alpha=0.5)
            ax3.scatter([0.0], [sensor_feats["sen_acc_ptp"] * 0.45], color="red", s=60, zorder=5, label=f"Impact PtP: {sensor_feats['sen_acc_ptp']:.2f}g")
            ax3.set_title(f"(3) {'Simulated' if shock_is_simulated else 'Supplied'} Shock Window\nSpeed: {speed_mps*3.6:.1f} km/h", fontsize=11, fontweight="bold")
            ax3.set_xlabel("Time (seconds)", fontsize=9)
            ax3.set_ylabel("Shock Az (g)", fontsize=9)
            ax3.grid(True, linestyle="--", alpha=0.5)
            ax3.legend(loc="upper right", fontsize=8)
            
            # Panel 4: Metric Depth Elevation Heatmap
            ax4 = fig.add_subplot(2, 3, 4)
            im4 = ax4.imshow(depth_map_cm, cmap="inferno", aspect="auto")
            cbar = plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
            cbar.set_label("Depth (cm)", fontsize=10, fontweight="bold")
            ax4.set_title(f"(4) Estimated Depth (illustrative shape)\nPeak Depth: {est_depth_cm:.2f} cm | Mean: {np.mean(depth_map_cm):.2f} cm", fontsize=11, fontweight="bold")
            ax4.set_xlabel("Width X (pixels)", fontsize=9)
            ax4.set_ylabel("Length Y (pixels)", fontsize=9)
            
            # Panel 5: 3D Surface Bathymetry Mesh
            ax5 = fig.add_subplot(2, 3, 5, projection="3d")
            step = max(1, w_box // 30)
            X_s = x_metric[::step, ::step]
            Y_s = y_metric[::step, ::step]
            Z_s = z_elevation_metric[::step, ::step]
            surf = ax5.plot_surface(X_s, Y_s, Z_s, cmap="magma", edgecolor="none", alpha=0.92)
            ax5.set_title(f"(5) 3D Surface Elevation Mesh\nExcavation Vol: {volume_litres:.2f} Litres", fontsize=11, fontweight="bold")
            ax5.set_xlabel("W (cm)", fontsize=8)
            ax5.set_ylabel("L (cm)", fontsize=8)
            ax5.set_zlabel("Elev (cm)", fontsize=8)
            ax5.view_init(elev=28, azim=-58)
            
            # Panel 6: Maintenance Audit & Telemetry Gauge
            ax6 = fig.add_subplot(2, 3, 6)
            ax6.axis("off")
            gauge_colors = {1: "#2ca02c", 2: "#ff7f0e", 3: "#d62728"}
            g_c = gauge_colors.get(severity_tier, "black")
            
            summary_text = (
                f"UNIFIED DAMAGE AUDIT REPORT\n"
                f"-----------------------------------------\n"
                f"• Target Classification : {tier_label.upper()}\n"
                f"• Physical Width (W)    : {phys_w_cm:.1f} cm\n"
                f"• Physical Length (L)   : {phys_l_cm:.1f} cm\n"
                f"• Estimated Depth       : {est_depth_cm:.2f} cm\n"
                f"• Detector Confidence   : {'none' if conf is None else f'{conf:.2f}'}\n"
                f"• Cavity Fill Ratio     : {seg_metrics['seg_fill_ratio']*100:.1f} %\n"
                f"• Shock ({'simulated' if shock_is_simulated else 'uploaded'})     : {sensor_feats['sen_acc_ptp']:.2f} g\n"
                f"• CAD 3D Point Cloud    : {os.path.basename(ply_path)}\n"
                f"-----------------------------------------\n"
                + "Depth is estimated, not measured"
            )
            ax6.text(0.05, 0.50, summary_text, fontsize=10, family="monospace",
                     verticalalignment="center", bbox=dict(boxstyle="round,pad=0.8", facecolor="#f5f7fa", edgecolor=g_c, lw=2.5))
            ax6.set_title("(6) Summary of Estimates", fontsize=11, fontweight="bold")
            
            plt.suptitle(f"UNIFIED MULTI-MODAL POTHOLE RECONSTRUCTION & DEPTH AUDIT ENGINE\n"
                         f"Location: [{norm_cx:.2f}, {norm_cy:.2f}] | Ground Z: {z_ground:.2f}m | Estimated Depth: {est_depth_cm:.2f} cm | {tier_label.upper()}",
                         fontsize=13, fontweight="bold", y=0.98)
                         
            dash_path = os.path.join(self.outputs_dir, f"{output_prefix}_dashboard_{p_idx+1}.png")
            plt.savefig(dash_path, bbox_inches="tight")
            plt.close(fig)
            print(f"  -> Generated Unified Dashboard: {dash_path}")
            
            # Draw high-visibility skeuobrutalist bounding box on annotated scene
            box_colors = {1: (0, 230, 118), 2: (255, 171, 0), 3: (255, 60, 0)}
            b_col = box_colors.get(severity_tier, (255, 107, 53))
            cv2.rectangle(annotated_scene, (x1, y1), (x2, y2), b_col, 3)
            tag_text = f"#{p_idx+1}: {tier_label.split(':')[1].strip()} (est. {est_depth_cm:.1f}cm, {conf_label})"
            (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            tag_x = max(0, min(x1, im_w - tw - 10))
            cv2.rectangle(annotated_scene, (tag_x, max(0, y1 - 25)), (tag_x + tw + 10, y1), b_col, -1)
            cv2.putText(annotated_scene, tag_text, (tag_x + 5, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            
            pothole_entry = {
                "pothole_id": p_idx + 1,
                "confidence": None if conf is None else round(float(conf), 3),
                "ground_distance_m": round(float(z_ground), 2),
                "geometry_reliable": geometry.reliable,
                "est_depth_cm": round(float(est_depth_cm), 2),
                "depth_source": "size prior, not measured",
                "bbox": [x1, y1, x2, y2],
                "dimensions": {
                    "width_cm": round(float(phys_w_cm), 1),
                    "length_cm": round(float(phys_l_cm), 1),
                    "volume_cm3": round(float(volume_cm3), 1),
                    "volume_litres": round(float(volume_litres), 3)
                },
                "severity": {
                    "tier_code": severity_tier,
                    "tier_label": tier_label
                },
                "segmentation": seg_metrics,
                "sensor_telemetry": sensor_feats,
                "shock_is_simulated": shock_is_simulated,
                "artifacts": {
                    "dashboard_png": dash_path,
                    "point_cloud_ply": ply_path
                }
            }
            potholes_summary.append(pothole_entry)
            
        # The horizon that the camera settings imply, so the user can compare it with the photo
        horizon_y = int(round(camera.horizon_row(im_w, im_h) * im_h))
        if 0 <= horizon_y < im_h:
            cv2.line(annotated_scene, (0, horizon_y), (im_w, horizon_y), (0, 240, 255), 2)
            cv2.putText(annotated_scene, "horizon from camera settings", (8, max(14, horizon_y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 255), 2)

        scene_annotated_path = os.path.join(self.outputs_dir, f"{output_prefix}_annotated_scene.png")
        cv2.imwrite(scene_annotated_path, cv2.cvtColor(annotated_scene, cv2.COLOR_RGB2BGR))
        
        report_path = os.path.join(self.reports_dir, f"{output_prefix}_audit_report.json")
        with open(report_path, "w") as f:
            json.dump(potholes_summary, f, indent=4)
        print(f"  -> Saved Audit Manifest: {report_path}\n")
        return {
            "status": "success" if potholes_summary else "no_pothole",
            "potholes_analyzed": len(potholes_summary),
            "off_road_boxes": off_road_boxes,
            "report_path": report_path,
            "annotated_scene_path": scene_annotated_path,
            "detection_mode": detection_mode
        }

def demo():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    pipeline = UnifiedPotholePipeline()
    
    # Select sample road test image
    test_imgs = glob.glob(os.path.join(project_root, "data", "pothole_detector_dataset", "images", "test", "*.jpg"))
    if not test_imgs:
        test_imgs = glob.glob(os.path.join(project_root, "data", "dashcam_data", "**", "*.jpg"), recursive=True)
        
    sample_img = test_imgs[0]
    print(f"Running Unified Pipeline Demo on: {sample_img}")
    res = pipeline.run_scene_inference(sample_img, output_prefix="unified_demo")
    print(f"Demo complete: {res}")

if __name__ == "__main__":
    demo()
