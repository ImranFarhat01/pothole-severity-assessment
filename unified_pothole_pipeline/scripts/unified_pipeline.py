"""
=============================================================================
UNIFIED POTHOLE PIPELINE: DETECTION, SIZE AND 3D ILLUSTRATION
=============================================================================
Author: EPICS DSN3099
Unified Stages Executed per Scene:
  1. YOLOv8 Road Cavity Localization (Filters clean asphalt, walls, curbs, vehicles)
  2. Multi-Spectral Color Segmentation (Adaptive Otsu + CIE-LAB Chrominance Mask)
  3. Flat-Ground Camera Geometry (distance, width and length of each box)
  4. Shock Descriptors from the supplied or simulated acceleration window
  5. 3D Illustration & .PLY Point Cloud Export (pothole_3d.py)
  6. 6-Panel Summary Picture & Machine-Readable Report

The depth behind the 3D illustration is estimated from the size of the box, not
measured. On potholes measured by laser that estimate was no better than guessing
the usual depth (depth_validation/README.md), so no severity is built on it.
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
from ultralytics import YOLO

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pothole_3d import UNKNOWN_LENGTH_RATIO, from_photo
from road_geometry import DEFAULT_CAMERA, box_geometry, depth_prior_cm

MIN_BOX_PX = 10    # Smaller boxes are too rough to size
SMOOTH_SIDE = 1280  # Longest side in pixels of the copy that the detector searches


def shrink_smoothly(img_bgr):
    """A smaller copy of a big photo, with nearby pixels averaged.

    YOLO shrinks photos to 640 px by skipping pixels, which leaves false speckle on
    big photos. Better on average on new Indian photos, but the test did not pass
    its rule: pothole_detector_retraining/README_SMOOTH.md.
    """
    scale = SMOOTH_SIDE / max(img_bgr.shape[:2])
    if scale >= 1:
        return img_bgr
    return cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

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

    # ── STAGE 2: SHOCK DESCRIPTORS ──
    def process_sensor_shock(self, acc_z_array, fs=20.0, speed_mps=11.0):
        """Processes vertical acceleration window to compute shock descriptors."""
        ptp_acc = float(np.ptp(acc_z_array))
        rms_acc = float(np.sqrt(np.mean(acc_z_array ** 2)))
        dt = 1.0 / fs
        jerk = np.diff(acc_z_array) / dt if len(acc_z_array) > 1 else np.array([0.0])
        rms_jerk = float(np.sqrt(np.mean(jerk ** 2)))
        return {
            "sen_acc_ptp": ptp_acc,
            "sen_acc_rms": rms_acc,
            "sen_rms_jerk": rms_jerk,
            "sen_speed_mps": speed_mps
        }

    def detect(self, img_bgr, conf_thresh=0.15):
        """Potholes in one frame as a list of (box in pixels, confidence)."""
        result = self.yolo_model.predict(shrink_smoothly(img_bgr), conf=conf_thresh, iou=0.35, verbose=False)[0]
        h, w = img_bgr.shape[:2]
        found = zip(result.boxes.xyxyn.cpu().numpy() * (w, h, w, h), result.boxes.conf.cpu().numpy())
        return [(box, conf) for box, conf in found if min(box[2] - box[0], box[3] - box[1]) >= MIN_BOX_PX]

    # ── MASTER END-TO-END EXECUTION ──
    def run_scene_inference(self, image_path, sensor_acc_z=None, speed_mps=11.5, fs=20.0, output_prefix="pothole_run", conf_thresh=0.15, fallback_to_cavity=False, shock_is_simulated=False, camera=DEFAULT_CAMERA, known_boxes=None):
        """
        Executes detection, segmentation, size estimation and the 3D illustration.

        When the detector finds nothing the scene is reported as having no pothole.
        fallback_to_cavity=True instead analyses the largest dark region, for
        close-up photos that the detector was not trained on. Those results carry
        no confidence score, because nothing has recognised them as a pothole.
        known_boxes, a list of (box, confidence), skips the detector. A video uses it,
        because its potholes were already found.
        """
        print(f"\n[UnifiedPipeline] Processing Scene: {image_path}")
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Image could not be read: {image_path}")
        im_h, im_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # 1. Run YOLOv8 Pothole Detection with customizable threshold
        found = self.detect(img_bgr, conf_thresh) if known_boxes is None else known_boxes
        boxes = [box for box, _ in found]
        scores = [score for _, score in found]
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
            if min(w_box, h_box) < MIN_BOX_PX:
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
            
            conf_label = "unconfirmed" if conf is None else f"conf {conf:.2f}"
            
            # ── 3D ILLUSTRATION ──
            shape_length_m = geometry.length_m if geometry.reliable else geometry.width_m * UNKNOWN_LENGTH_RATIO
            est_depth_cm = depth_prior_cm(geometry.width_m, shape_length_m)
            surface = from_photo(img_bgr, (x1, y1, x2, y2), seg_mask, est_depth_cm, camera=camera)
            ply_path = os.path.join(self.outputs_dir, f"{output_prefix}_pothole_{p_idx+1}.ply")
            with open(ply_path, "w") as f:
                f.write(surface.ply())
            
            # ── 6-PANEL SUMMARY ──
            fig = plt.figure(figsize=(20, 12), dpi=150)
            plt.subplots_adjust(wspace=0.25, hspace=0.30)
            
            # Panel 1: YOLOv8 Scene Detection
            ax1 = fig.add_subplot(2, 3, 1)
            vis_scene = img_rgb.copy()
            cv2.rectangle(vis_scene, (x1, y1), (x2, y2), (255, 60, 0), 3)
            cv2.putText(vis_scene, f"Pothole #{p_idx+1} ({conf_label})",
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
            
            # Panels 4 and 5: 3D illustration, from above and at an angle
            ax4 = fig.add_subplot(2, 3, 4)
            view = ax4.pcolormesh(surface.x_cm, surface.y_cm, -surface.z_cm, cmap="inferno", shading="nearest")
            fig.colorbar(view, ax=ax4, fraction=0.046, pad=0.04, label="Depth (cm)")
            ax4.set_aspect("equal")
            ax4.set_title(f"(4) Illustration, depth not measured\nSeen from above | Assumed depth: {est_depth_cm:.1f} cm", fontsize=11, fontweight="bold")
            ax4.set_xlabel("Width (cm)", fontsize=9)
            ax4.set_ylabel("Length along the road (cm)", fontsize=9)
            
            ax5 = fig.add_subplot(2, 3, 5, projection="3d")
            ax5.plot_surface(*np.meshgrid(surface.x_cm, surface.y_cm), surface.z_cm, cmap="magma", edgecolor="none")
            ax5.set_title(f"(5) Illustration, depth not measured\nVolume if that depth is right: {surface.volume_litres:.1f} litres", fontsize=11, fontweight="bold")
            ax5.set_xlabel("Width (cm)", fontsize=8)
            ax5.set_ylabel("Length (cm)", fontsize=8)
            ax5.set_zlabel("Height (cm)", fontsize=8)
            ax5.view_init(elev=28, azim=-58)
            
            # Panel 6: Summary
            ax6 = fig.add_subplot(2, 3, 6)
            ax6.axis("off")
            summary_text = (
                f"POTHOLE SUMMARY\n"
                f"-----------------------------------------\n"
                f"• Physical Width (W)    : {phys_w_cm:.1f} cm\n"
                f"• Physical Length (L)   : {f'{phys_l_cm:.1f} cm' if geometry.reliable else 'unknown'}\n"
                f"• Detector Confidence   : {'none' if conf is None else f'{conf:.2f}'}\n"
                f"• Cavity Fill Ratio     : {seg_metrics['seg_fill_ratio']*100:.1f} %\n"
                f"• Shock ({'simulated' if shock_is_simulated else 'uploaded'})     : {sensor_feats['sen_acc_ptp']:.2f} g\n"
                f"-----------------------------------------\n"
                "Depth is assumed for the 3D picture only.\n"
                "Measure depth and severity on site"
            )
            ax6.text(0.05, 0.50, summary_text, fontsize=10, family="monospace",
                     verticalalignment="center", bbox=dict(boxstyle="round,pad=0.8", facecolor="#f5f7fa", edgecolor="#1f77b4", lw=2.5))
            ax6.set_title("(6) Summary", fontsize=11, fontweight="bold")
            
            plt.suptitle(f"POTHOLE DETECTION, SIZE AND 3D ILLUSTRATION\n"
                         f"Location: [{norm_cx:.2f}, {norm_cy:.2f}] | Ground Z: {z_ground:.2f}m",
                         fontsize=13, fontweight="bold", y=0.98)
                         
            dash_path = os.path.join(self.outputs_dir, f"{output_prefix}_dashboard_{p_idx+1}.png")
            plt.savefig(dash_path, bbox_inches="tight")
            plt.close(fig)
            print(f"  -> Generated Unified Dashboard: {dash_path}")
            
            # Draw high-visibility skeuobrutalist bounding box on annotated scene
            b_col = (255, 171, 0)
            cv2.rectangle(annotated_scene, (x1, y1), (x2, y2), b_col, 3)
            tag_text = f"#{p_idx+1}: pothole ({conf_label})"
            (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            tag_x = max(0, min(x1, im_w - tw - 10))
            cv2.rectangle(annotated_scene, (tag_x, max(0, y1 - 25)), (tag_x + tw + 10, y1), b_col, -1)
            cv2.putText(annotated_scene, tag_text, (tag_x + 5, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            
            pothole_entry = {
                "pothole_id": p_idx + 1,
                "confidence": None if conf is None else round(float(conf), 3),
                "ground_distance_m": round(float(z_ground), 2),
                "geometry_reliable": geometry.reliable,
                "bbox": [x1, y1, x2, y2],
                "dimensions": {
                    "width_cm": round(float(phys_w_cm), 1),
                    "length_cm": round(float(phys_l_cm), 1)
                },
                "illustration_3d": {
                    "assumed_depth_cm": round(float(est_depth_cm), 1),
                    "depth_measured": surface.depth_is_measured,
                    "depth_source": surface.source_text,
                    "length_known": surface.length_known,
                    "volume_litres_if_depth_is_right": round(surface.volume_litres, 1)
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
