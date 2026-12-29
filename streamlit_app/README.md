# Skeuobrutalism Pothole Audit & 3D Reconstruction Web Suite

A tactical, high-contrast **Skeuobrutalist Streamlit Web Dashboard** for the detection, size, segmentation and 3D code in this repository.

---

## 1. Visual & Architectural Design System (Skeuobrutalism)

- **Palette**: Canvas `#f4f0eb`, tactical accent yellow `#ffdf00`, hazard orange `#ff6b35`, neon cyan `#00f0ff`, and signal green `#00e575`.
- **Card Containers**: Solid `3px solid #121212` borders with `5px 5px 0px #121212` hard drop-shadows and tactile elevation shifts on `:hover` and `:active`.
- **Typography**: Industrial headline styling via `Space Grotesk` and terminal code fonts via `JetBrains Mono`.

---

## 2. Input

A road photo, a road video (first 30 seconds, up to 50 MB) or a sample photo. For a video, the app lists every pothole once and you choose which one the tabs show. Potholes seen in only one frame are marked, because they may be false alarms.

## 3. Tabs

1. **Full scene and summary**: the photo with its boxes, width, length, detector confidence and a 6-panel summary picture.
2. **3D reconstruction**: a 3D view, cross-sections, volume and `.PLY` download for one pothole or all of them. The depth is estimated from the size, so the view is marked as an illustration. Type in a depth measured on site to use it instead. For a video, the button "Measure the depth from the video" appears once you confirm the camera settings. It gives a measured depth and shape, or says "not sure" and why. It takes up to a minute or two and needs about 0.5 GB of extra memory for 1080p video.
3. **Real potholes in 3D**: potholes on German roads whose shape was measured by laser (CARD dataset, CC BY 4.0).
4. **Segmentation**: the dark area inside each box and its shape numbers.
5. **Sensor**: the shock waveform, simulated unless you upload one.
6. **Report**: everything above as JSON.

---

## 4. How to Launch the Web App

From the workspace root:
```powershell
streamlit run streamlit_app\app.py
```
Or open in your browser:
👉 **`http://localhost:8501`**
