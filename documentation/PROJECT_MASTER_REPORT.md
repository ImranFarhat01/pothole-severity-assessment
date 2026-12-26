# EPICS DSN3099 — Master Project Technical Report
**Project Title**: Vision-Inertial 3D Pothole Detection, Multimodal Bathymetric Profiling, and Rural Road Safety Engine  
**Course Code**: DSN3099 — Engineering Projects in Community Service (EPICS)  
**System Designation**: CAVIS (Cavity Assessment via Vision, Inertial and Segmentation)
**Repository**: [DSNEPICS_Pothole_Detection](https://github.com/HimanshuMahajan2111/DSNEPICS_Pothole_Detection.git)  
**Primary Standard**: Indian Roads Congress (IRC:82-2015) & ASTM D6433  

> **Status, December 2026.** This describes the November 2026 design, not what the app does today. Later checks changed several parts:
> - **Depth and severity from one photo do not work.** On 78 laser-measured potholes the depth formula was no better than a plain guess, so the app gives no severity, repair quantities or safe speed.
> - **Fusion and the quarter-car model are not used by the app.** No camera and vibration data were recorded together. The fusion model was trained on simulated sensor inputs.
> - **Distance and width hold up** when the camera height and tilt are measured.
>
> Current results are in the [README](../README.md#results), and the depth tests in [depth_validation](../depth_validation/README.md).

---

## Executive Summary

Rural road networks represent over 70% of India's road infrastructure under initiatives such as the Pradhan Mantri Gram Sadak Yojana (PMGSY). However, rural roads suffer from accelerated bituminous deterioration, severe moisture-induced stripping, and unmonitored structural pothole formation. Conventional road inspection techniques—relying on manual visual surveys, walking rods, or expensive laser profiler vehicles (costing ₹50 Lakhs to ₹2 Crores)—are logistically and financially unviable for routine rural maintenance.

This project introduces **CAVIS** (Cavity Assessment via Vision, Inertial and Segmentation), a research prototype for pothole detection from road images and from vehicle vibration. The two sources were recorded separately and are evaluated separately. The design also describes a 2-DOF Quarter-Car model and a fusion model, which were tested only on simulated inputs. What the project has so far:
1. **Pothole Detection**: a YOLOv8s detector with validation mAP50 of 0.544, and precision 0.60 and recall 0.55 on 153 test images. None of the test images is free of potholes, so its false alarm rate on clean roads is unknown.
2. **Vibration Detection**: ROC-AUC 0.888 for pothole windows, leaving one trip out at a time over 1,561 recorded windows. It shows that a pothole was hit, not how deep it was.
3. **3D View**: an illustration of each pothole with a `.PLY` point cloud. The depth is estimated from the size and the shape inside is a typical bowl, so neither is a measurement.
4. **Repair Quantities (design only)**: formulas for step-cut size, cold-mix mass, bags and tack coat. They need a measured depth, so the app no longer shows them.
5. **Dashboard**: a Streamlit app with six tabs, described in [streamlit_app/README.md](../streamlit_app/README.md).

The diagram shows the November design. The app today uses the detector, the segmenter, the camera geometry and the 3D view.

```mermaid
flowchart TD
    subgraph Data_Acquisition ["1. Multi-Modal Ingestion"]
        A[Monocular Dashcam Feed] --> B[Optical Frame Preprocessing]
        C[3-Axis IMU Accelerometer] --> D[Kinematic Shock Extraction]
    end

    subgraph Perception ["2. Deep Perception & Dynamics"]
        B --> E[YOLOv8s Spatial Detector]
        B --> F[MiDaS DPT-Hybrid Monocular Depth]
        B --> G[CIE-LAB / HSV Cavity Segmenter]
        D --> H[2-DOF Quarter-Car Inversion]
    end

    subgraph Fusion ["3. Tri-Branch Multimodal Fusion"]
        E --> I[10-D Standardized Feature Vector]
        F --> I
        G --> I
        H --> I
        I --> J[Gradient Boosted & Ridge Regressor]
        I --> K[Random Forest 3-Tier Classifier]
    end

    subgraph Reconstruction ["4. 3D Bathymetry & CAD"]
        J --> L[Euclidean Distance Transform L2]
        K --> L
        G --> L
        L --> M[Tensile Asphalt Shear Cliff Model]
        M --> N[Aggregate Rock Roughness Generator]
        N --> O[3D Mesh Datum Z=0 & CAD .PLY Cloud]
    end

    subgraph Logistics ["5. Civil & Vehicle Safety Engine"]
        J --> P[IRC:82 Step-Cut Geometry]
        P --> Q[Cold-Mix Mass & 25kg Bags]
        P --> R[RS-1 Emulsion Tack Volume]
        H --> S[Suspension Bottoming & Safe Speed]
        O --> T[Skeuobrutalist 5-Tab Dashboard]
        Q --> T
        R --> T
        S --> T
    end
```

---

## 1. Problem Formulation & Community Motivation

### 1.1 Societal & Economic Impact
In rural regions, deteriorated roads impede medical emergencies, agricultural produce transport, and school transit. According to the Ministry of Road Transport and Highways (MoRTH), road accidents caused by potholes claim over 2,000 lives annually in India, with unpaved and rural roads accounting for a disproportionately high fatality-to-incident ratio.

### 1.2 The Technological Gap
Existing approaches suffer from fundamental limitations:
- **Computer Vision Only**: Sensitive to shadow occlusions, moisture ponding, and lighting variations; unable to perceive true physical cavity depth.
- **Vibration/IMU Only**: High false-positive rates caused by speed breakers, bridge expansion joints, gravel chatter, or driver braking maneuvers.
- **Laser Profiling (LiDAR / ROMDAS)**: Prohibitively expensive capital expenditure ($>\$50,000$) requiring specialized vehicles that cannot navigate narrow village tracks.

### 1.3 Proposed EPICS Solution
The aim is to confirm a pothole seen by the camera with the shock felt by the vehicle, and to place each shock using the camera. This has not been shown yet: it needs camera and vibration data recorded on the same drive, which the project does not have.

---

## 2. Hardware Architecture & System Flow

The planned hardware is a low-cost platform (e.g., in-cabin smartphone, Raspberry Pi 5, or NVIDIA Jetson Orin Nano). None of these has been built or tested:

| Component | Specification | Deployment Location | Function |
| :--- | :--- | :--- | :--- |
| **Monocular Camera** | 1080p @ 30 FPS, $70^\circ$ Horizontal FOV | Windshield interior behind rearview mirror | Forward road surface capture, obstacle & cavity bounding |
| **Inertial Sensor (IMU)** | 3-Axis Accelerometer ($\pm 16g$), Gyroscope ($\pm 2000^\circ/\text{s}$), $f_s = 20\text{--}100\text{ Hz}$ | Rigidly affixed to vehicle chassis/dashboard | Transient shock vibration and vertical jerk capture |
| **GNSS Unit** | Multi-constellation GPS/NavIC ($1\text{--}5\text{ Hz}$) | Integrated with compute unit | Spatial geo-tagging, chainage tracking, speed measurement ($v_x$) |
| **Processing Unit** | Quad-Core CPU + CUDA Tensor Cores | In-cabin dash mount | Real-time multi-modal pipeline execution & local logging |

---

## 3. Computer Vision & Spatial Object Detection Pipeline

### 3.1 Model Architecture
The spatial detection module utilizes **YOLOv8s** (Small), chosen as a balance between speed and detail. Its speed on edge hardware has not been measured. The architecture comprises:
- **Backbone**: CSPDarknet with Cross-Stage Partial connections and Spatial Pyramid Pooling Fast (SPPF) for multi-scale receptive field capture.
- **Neck**: Path Aggregation Network (PANet) fusing low-level edge features with semantic contextual layers.
- **Head**: Decoupled anchor-free prediction heads separating classification from bounding box regression.

### 3.2 Loss Function Formulation
The network optimizes a tripartite loss function:
$$\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}} + \lambda_{\text{cls}} \mathcal{L}_{\text{VFL}}$$

1. **Complete Intersection over Union ($\mathcal{L}_{\text{CIoU}}$)**:
   $$\mathcal{L}_{\text{CIoU}} = 1 - \text{IoU} + \frac{\rho^2(b, b^{\text{gt}})}{c^2} + \alpha v$$
   $$\alpha = \frac{v}{(1 - \text{IoU}) + v}, \quad v = \frac{4}{\pi^2}\left(\arctan\frac{w^{\text{gt}}}{h^{\text{gt}}} - \arctan\frac{w}{h}\right)^2$$
   Enforces spatial overlap, center coordinate alignment ($\rho$), and aspect ratio invariance ($v$).
2. **Distribution Focal Loss ($\mathcal{L}_{\text{DFL}}$)**:
   Models bounding box boundaries as continuous probabilistic distributions around ground-truth coordinates, resolving ambiguity in jagged and eroded pothole edges.
3. **Varifocal Loss ($\mathcal{L}_{\text{VFL}}$)**:
   Addresses class imbalance by weighting positive samples with their continuous IoU scores. The Ultralytics YOLOv8 code used here trains with binary cross-entropy for this term, not varifocal loss.

### 3.3 Camera Frustum Geometry & Metric Scaling
To convert 2D normalized bounding box coordinates $[w_{\text{norm}}, h_{\text{norm}}]$ into real metric dimensions (centimeters), pinhole perspective projection is applied under assumed mounting parameters:
- Horizontal Field of View: $\text{FOV}_H = 70^\circ \approx 1.2217\text{ rad}$
- Normalized Focal Length ($F_{\text{norm}}$):
  $$F_{\text{norm}} = \frac{1}{2 \cdot \tan\left(\frac{\text{FOV}_H}{2}\right)} \approx 0.7141$$
- **Ground distance ($Z$)**, from the bottom edge of the box $y_b$:
  $$Z = \frac{f_v \cdot H_{\text{cam}}}{y_b - y_h}, \quad f_v = F_{\text{norm}} \cdot \frac{W_{\text{img}}}{H_{\text{img}}}$$
- **Width and length**, with $y_t$ the top edge of the box:
  $$W_{\text{phys}} = \frac{w_{\text{norm}} \cdot Z}{F_{\text{norm}}} \times 100 \quad [\text{cm}], \quad L_{\text{phys}} = \left( \frac{f_v \cdot H_{\text{cam}}}{y_t - y_h} - Z \right) \times 100 \quad [\text{cm}]$$
  The camera height $H_{\text{cam}} = 1.25\text{ m}$, horizon $y_h = 0.45$ and field of view are assumed values, not a calibration, so the app now lets the user set the camera. With the camera measured, distance was off by 1.8% and width by 14% on laser-measured roads (CARD), and length read about 1.6 times too long. $w_{\text{norm}}$ is a fraction of image width; $y_b$, $y_t$ and $y_h$ are fractions of image height. Implemented in `road_geometry.py`.
- **Depth prior**, $W$ and $L$ in metres. This is a hand-chosen formula. Checked in December 2026 on 78 laser-measured potholes (CARD), it was off by 1.19 cm, no better than a plain guess (1.06 cm):
  $$\hat{D} = \text{clip}\left( 3.2 \sqrt{W} \left( \frac{W}{L} \right)^{0.2}, \ 1.2, \ 12.0 \right) \quad [\text{cm}]$$
- **Projected Surface Area**:
  $$A_{\text{rect}} = W_{\text{phys}} \times L_{\text{phys}} \quad [\text{cm}^2], \quad A_{\text{ellip}} = \frac{\pi}{4} \cdot W_{\text{phys}} \cdot L_{\text{phys}} \quad [\text{cm}^2]$$

---

## 4. Monocular Depth & Photometric Extraction

### 4.1 Dense Prediction Transformer (MiDaS DPT-Hybrid)
The monocular depth module estimates scene depth directly from single RGB images using a vision transformer backbone. Transformer tokens capture long-range contextual dependencies across the road horizon, while convolutional reassembly blocks reconstruct fine-grained spatial disparity maps $\mathcal{D}(u, v)$.
- **Relative Inverse Disparity**:
  $$d_{\text{rel}}(u, v) = \frac{1}{\mathcal{D}(u, v) + \epsilon}$$

### 4.2 Optical Feature Descriptors
Within each detected cavity mask $\Omega_{\text{cavity}}$ and surrounding road datum $\Omega_{\text{datum}}$:
1. **Optical Depth Differential ($\Delta d_{\text{midas}}$)**:
   $$\Delta d_{\text{midas}} = \text{percentile}_{90}\left(d_{\text{rel}} \in \Omega_{\text{cavity}}\right) - \text{percentile}_{10}\left(d_{\text{rel}} \in \Omega_{\text{cavity}}\right)$$
2. **Relative Depth Ratio ($\mathcal{R}_{\text{midas}}$)**:
   $$\mathcal{R}_{\text{midas}} = \frac{\bar{d}_{\text{cavity}} + 1.0}{\bar{d}_{\text{datum}} + 1.0}$$
3. **Photometric Luminance Cavity Drop ($\Delta \mathcal{L}_{\text{lum}}$)**:
   Road depressions produce internal shadow traps and light attenuation:
   $$\Delta \mathcal{L}_{\text{lum}} = \text{clip}\left( \frac{\bar{I}_{\text{datum}} - \bar{I}_{\text{cavity}}}{\bar{I}_{\text{datum}} + 10^{-4}}, \ 0.05, \ 0.70 \right)$$
   where $I(u, v) = 0.299R + 0.587G + 0.114B$ is grayscale luminance.

---

## 5. Vehicle Kinematics & Quarter-Car Suspension Dynamics

### 5.1 Two-Degree-of-Freedom (2-DOF) Mathematical Model
The vehicle suspension dynamics are modeled as a linear quarter-car system traveling at longitudinal velocity $v_x$:

$$\begin{aligned}
m_s \ddot{z}_s(t) + c_s (\dot{z}_s - \dot{z}_u) + k_s (z_s - z_u) &= 0 \\
m_u \ddot{z}_u(t) + c_s (\dot{z}_u - \dot{z}_s) + k_s (z_u - z_s) + k_t (z_u - z_r) &= 0
\end{aligned}$$

Where:
- $m_s = 320\text{ kg}$: Sprung mass (chassis payload allocated per wheel)
- $m_u = 45\text{ kg}$: Unsprung mass (tire, wheel rim, hub, and brake caliper)
- $k_s = 28,000\text{ N/m}$: Main suspension coil spring rate
- $c_s = 1,400\text{ N}\cdot\text{s/m}$: Shock absorber viscous damping coefficient
- $k_t = 190,000\text{ N/m}$: Pneumatic tire vertical spring rate
- $z_r(t)$: Road profile input displacement representing the pothole vertical cavity profile

### 5.2 Kinematic Shock Feature Extraction
From the vertical acceleration signal $a_z(t)$:
1. **Transient Wheel Dwell Time**:
   $$\Delta t_{\text{dwell}} = \frac{L_{\text{phys}} / 100}{v_x}$$
2. **Peak-to-Peak Dynamic Acceleration**:
   $$a_{\text{ptp}} = \max(a_z) - \min(a_z) \quad [g]$$
3. **Root Mean Square (RMS) Acceleration**:
   $$a_{\text{rms}} = \sqrt{\frac{1}{N} \sum_{i=1}^N a_{z,i}^2} \quad [g]$$
4. **RMS Vertical Jerk Rate**:
   $$\text{Jerk}_{\text{rms}} = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N-1} \left( \frac{a_{z, i+1} - a_{z, i}}{\Delta t} \right)^2} \quad [g/\text{s}]$$
5. **Quarter-Car Dynamic Depth Inversion**:
   A linear formula with hand-chosen constants. It has not been checked against measured depths. In the CARD data, deeper potholes did not shake the car more:
   $$D_{\text{qc}} = \text{clip}\left( 1.15 + 4.90 \cdot a_{\text{ptp}}, \ 0.90\text{ cm}, \ 11.00\text{ cm} \right) \quad [\text{cm}]$$
6. **Absorbed Shock Kinetic Energy**:
   $$E_k = \frac{1}{2} k_s \left( \frac{D_{\text{qc}}}{100} \right)^2 \quad [\text{Joules}]$$

---

## 6. Tri-Branch Multimodal Fusion Engine

### 6.1 Feature Integration Vector
The fusion model was trained on simulated sensor inputs and the app does not use it. Optical features and kinematic features are concatenated into a 10-dimensional representation:

$$\mathbf{x} = \Big[ w_{\text{bbox}}, \ h_{\text{bbox}}, \ \text{Area}_{\text{box}}, \ \Delta d_{\text{midas}}, \ \mathcal{R}_{\text{midas}}, \ \Delta \mathcal{L}_{\text{lum}}, \ a_{\text{ptp}}, \ a_{\text{rms}}, \ \text{Jerk}_{\text{rms}}, \ D_{\text{qc}} \Big]^T \in \mathbb{R}^{10}$$

Features are standardized via Z-score scaling against the empirical training distribution:
$$\mathbf{z} = \frac{\mathbf{x} - \boldsymbol{\mu}}{\boldsymbol{\sigma}}$$

### 6.2 Regressor & Classifier Ensembles
- **Depth Regressor**: An ensemble combining Gradient Boosted Trees and regularized Ridge Regression trained under Huber loss:
  $$\hat{D}_{\text{fused}} = \sum_{m=1}^M \gamma_m f_m(\mathbf{z})$$
- **Severity Tier Classifier**: A calibrated Random Forest mapping features to 3 discrete operational categories:
  $$\mathcal{C}(\hat{D}) = \begin{cases} 
  \text{Tier 1 (Minor / Low)}, & \hat{D}_{\text{fused}} < 2.5\text{ cm} \\ 
  \text{Tier 2 (Moderate Severity)}, & 2.5\text{ cm} \le \hat{D}_{\text{fused}} < 5.0\text{ cm} \\ 
  \text{Tier 3 (Critical Hazard)}, & \hat{D}_{\text{fused}} \ge 5.0\text{ cm} 
  \end{cases}$$

The labels were made with thresholds of 3.2 cm and 6.5 cm, not the 2.5 cm and 5.0 cm shown here, which are the IRC:82-2015 size classes. The app does not give severity.

### 6.3 Agreement With the Depth Formula
> **What these numbers mean.** The target depth is the formula in the camera geometry section, and the sensor and segmentation inputs were simulated from it. The scores show that the model can recover that formula. They are not accuracy on real potholes. Three box measurements alone reach 97.4% on the same split.

| Agreement with the formula, 427 samples | Value |
| :--- | :--- |
| Mean absolute difference | $0.1758\text{ cm}$ |
| Same tier as the formula | $91.10\%$ |
| Balanced agreement | $93.84\%$ |

---

## 7. 3D View of a Pothole

> The shape below is a drawing rule, not a measurement. The current app uses a simpler bowl shape (`pothole_3d.py`) and marks the view as an illustration unless a measured depth is typed in.

### 7.1 Multi-Spectral Cavity Segmentation
Cavity boundaries are segmented using dual-color-space thresholding in CIE-LAB and HSV:
$$\mathcal{M}_{\text{cavity}}(u, v) = \left( L^*(u, v) < L^*_{\text{thresh}} \right) \lor \left( V(u, v) < V_{\text{thresh}} \land S(u, v) > S_{\text{min}} \right)$$
Followed by morphological opening and closing with an elliptical kernel ($5 \times 5$):
$$\mathcal{M} = (\mathcal{M}_{\text{cavity}} \oplus K) \ominus K$$

### 7.2 Euclidean Distance Transform ($L_2$)
For each point $(x, y) \in \mathcal{M}$, the shortest Euclidean distance to the intact road boundary is computed:
$$\mathcal{D}(x, y) = \min_{(u, v) \notin \mathcal{M}} \sqrt{(x - u)^2 + (y - v)^2}, \quad \mathcal{D}_{\text{norm}}(x, y) = \frac{\mathcal{D}(x, y)}{\max \mathcal{D}}$$

### 7.3 Tensile Asphalt Shear-Cliff Formulation
The November version drew potholes with a steep rim and a rough floor. The numbers were chosen by hand and not taken from measured potholes:
1. **Shear-Cliff Rim**: An immediate vertical depth drop of ~45% at the crack perimeter.
2. **Sub-base Floor**: An eroded, irregular floor modulated by exposed stone aggregate.

$$S(x, y) = \begin{cases} 
0.0, & (x, y) \notin \mathcal{M} \quad (\text{Surrounding Level Road Bed}) \\ 
0.45 + 0.55 \cdot \left[ \mathcal{D}_{\text{norm}}(x, y) \right]^{0.40}, & (x, y) \in \mathcal{M} \quad (\text{Shear Fracture Profile})
\end{cases}$$

### 7.4 Aggregate Rock Roughness & Surface Elevation Datum
The high-frequency stone texture is extracted via spatial high-pass filtering of the original camera crop:
$$\eta(x, y) = G_{\sigma=1.0} * \left( \frac{I(x, y) - \text{Blur}(I)}{255.0} \right) \cdot \lambda_{\text{rough}}$$
* **Composite Surface Elevation Datum ($Z(x, y)$)**:
  $$Z(x, y) = - \left( \hat{D}_{\text{fused}} \cdot S(x, y) \cdot [1 + \lambda_{\text{crevice}} \cdot \eta(x, y)] \right) + \text{Noise}_{\text{road}}(x, y)$$
  - Outside cavity perimeter: $Z(x, y) = 0.0\text{ cm}$ (flat pavement datum with $\pm 0.03\text{ cm}$ micro-texture).
  - Inside cavity perimeter: $Z(x, y) < 0.0\text{ cm}$, reaching $-\hat{D}_{\text{fused}}$ at peak cavity depth.

### 7.5 Volumetric Numerical Integration
The cavity volume is calculated using 2D discrete Riemann integration across the grid coordinate steps $\Delta x \cdot \Delta y$:
$$V_{\text{cavity}} = \sum_{i=1}^{N_x} \sum_{j=1}^{N_y} |Z(x_i, y_j)| \cdot \Delta x \cdot \Delta y \times 10^{-3} \quad [\text{Liters}]$$

### 7.6 3D Dynamic Aspect Ratio Scaling
To prevent vertical exaggeration spikes in interactive 3D viewers:
$$Z_{\text{ratio}} = \max\left( 0.20, \ \min\left( 0.50, \ \frac{\hat{D}_{\text{fused}}}{W_{\text{pad}}} \times 3.5 \right) \right)$$
$$\text{Aspect Ratio} = \left( 1.0, \ \frac{L_{\text{pad}}}{W_{\text{pad}}}, \ Z_{\text{ratio}} \right)$$

---

## 8. Civil & Structural Engineering Constraints (IRC:82:2015 & ASTM D6433)

> Sections 8.2 to 8.5 need a measured depth. The app no longer shows repair quantities, suspension risk or a safe speed.

### 8.1 Pothole Depth Classes
IRC:82-2015, clause 7.5.3.4, groups potholes by depth:

| Class | Depth |
| :--- | :--- |
| Small | Up to 25 mm |
| Medium | 25 to 50 mm |
| Large | More than 50 mm |

### 8.2 Step-Cut Box Geometry (project rule of thumb)
Potholes are normally cut to a rectangle with vertical faces before patching. The margins below are the project's own and are not quoted from IRC:82:

$$W_{\text{box}} = W_{\text{pothole}} + 15.0\text{ cm}, \quad L_{\text{box}} = L_{\text{pothole}} + 15.0\text{ cm}, \quad D_{\text{box}} = \max\left( D_{\text{fused}} + 1.0\text{ cm}, \ 4.0\text{ cm} \right)$$
$$V_{\text{box}} = \frac{W_{\text{box}} \times L_{\text{box}} \times D_{\text{box}}}{1000} \quad [\text{Liters}]$$

### 8.3 Dense Bituminous Cold-Mix Patch Mass & Bag Requirements
Cold-mix dense bituminous macadam (DBM) has a compacted density of $\rho = 2.35\text{ kg/L}$. An allowance factor of $+18\%$ ($\kappa_{\text{shrink}} = 0.18$) accounts for volume reduction during vibratory roller compaction:
$$M_{\text{patch}} = V_{\text{box}} \times 2.35 \times 1.18 \quad [\text{kg}]$$
$$\text{Standard 25 kg Bag Count } (N_{\text{bags}}) = \left\lceil \frac{M_{\text{patch}}}{25.0} \right\rceil$$

### 8.4 Rapid-Setting RS-1 Emulsion Tack Coat
A rapid-setting cationic bitumen emulsion (RS-1 per IS:8887) must be sprayed across the bed and vertical faces at $0.30\text{ kg/m}^2$:
$$A_{\text{tack}} = \frac{W_{\text{box}} \cdot L_{\text{box}}}{10000} + \frac{2 \cdot (W_{\text{box}} + L_{\text{box}}) \cdot D_{\text{box}}}{10000} \quad [\text{m}^2], \quad M_{\text{tack}} = A_{\text{tack}} \times 0.30 \quad [\text{kg}]$$

### 8.5 Vehicle Dynamics & Speed Constraints
These formulas and limits were chosen by hand. They have no source or test behind them and must not be used as driving advice.
1. **Suspension Travel Consumption**: Standard vehicle bump-stop clearance is $H_{\text{stop}} = 7.5\text{ cm}$:
   $$\Delta z_{\text{dyn}} = \min\left( 7.5\text{ cm}, \ D_{\text{fused}} \cdot \left[ \frac{v_x}{40.0} \right]^{0.42} \right)$$
   $$\text{Stroke Consumption Pct} = \min\left( 100\%, \ \frac{\Delta z_{\text{dyn}}}{7.5} \times 100\% \right)$$
   *(Values $>85\%$ represent bottoming-out hazards causing shock tower fatigue and steering deflection)*.
2. **Tire Blowout Safe Speed Ceiling ($V_{\text{safe}})**:
   $$V_{\text{safe}} = \max\left( 15.0\text{ km/h}, \ \min\left( 80.0\text{ km/h}, \ 40.0 \cdot \frac{4.2}{\max(D_{\text{fused}}, 1.0)} \right) \right)$$

---

## 9. Skeuobrutalist UI Architecture & Dashboard Layout

### 9.1 Design Philosophy: Skeuobrutalism
The interface departs from flat, sterile software conventions in favor of **Skeuobrutalism**—combining the physical tactile cues of heavy industrial telemetric equipment (embossed metal panels, screw-head rivets, tactile pushbuttons, mechanical toggle switches) with the bold typography, raw high-contrast borders, and stark functional minimalism of Neo-Brutalism.

### 9.2 Key UI Features & Tabs
This lists the November version. The current app has six tabs, takes photos and short videos, and leaves out severity, repair quantities, blowout risk and benchmark scores. See [streamlit_app/README.md](../streamlit_app/README.md).

1. **Header Console**: Main panel drag-and-drop uploader for custom user road photos and IMU CSV streams (no hidden taskbar uploaders); real-time file status indicators.
2. **Tab 1: Full Scene & 6-Panel Audit**:
   - Original road feed with overlaid YOLO bounding boxes and severity tags.
   - Comprehensive Output Constraints 2x2 grid (IRC:82-2015 depth class, box-cut geometry, Patch Mass & Bag count, Suspension & Blowout risk).
   - High-density telemetric diagnostic telemetry cards.
3. **Tab 2: All N Potholes 3D Bathymetry & CAD**:
   - Single-pothole focused inspection or simultaneous All-$N$ pothole grid.
   - Three rendering modes: Photorealistic Asphalt Texture, Bathymetric LiDAR Depth, and 3D Photogrammetric Point Cloud (True RGB).
   - Interactive 2D Cross-Section Profiles: Longitudinal $Z(X)$ and Transverse $Z(Y)$ slices with color-coded pavement layer boundaries (Wearing $\le 4\text{ cm}$, Binder $4\text{--}10\text{ cm}$, Sub-base $> 10\text{ cm}$).
   - 1-Click CAD Point Cloud (`.PLY`) and 6-panel diagnostic sheet download buttons.
4. **Tab 3: Multi-Spectral Segmentation**: CIE-LAB lightness, HSV saturation, and thresholded binary masks.
5. **Tab 4: Sensor Kinematics & Dynamics**: Quarter-car vibration waveform, acceleration response, and kinetic energy dissipation.
6. **Tab 5: Audit Manifest & Benchmarks**: Full JSON manifest viewer, holdout test metrics, confusion matrix, and regulatory reference matrix.

---

## 10. Software Engineering & Reproducibility

### 10.1 Softcoded Path Architecture
To ensure seamless execution across Windows, Linux, and macOS platforms without drive-letter errors, all paths are dynamically resolved via Python's standard `pathlib`:
```python
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "unified_pothole_pipeline" / "models"
OUTPUTS_DIR = PROJECT_ROOT / "unified_pothole_pipeline" / "outputs"
```

### 10.2 Auto-Bootstrapping Engine
To address the common operational issue where running `python app.py` exits without starting Streamlit, an auto-bootstrapper detects the execution environment and spawns the Streamlit web server automatically:
```python
if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is None:
        import sys
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--server.port=8501"]
        sys.exit(stcli.main())
```

---

## 11. Limitations, Societal PMGSY Alignment & Future Work

### 11.1 System Limitations
1. **Standing Water**: Deep water-filled potholes reflect sky light, occluding bottom texture for monocular depth models; the system has no working method for these yet.
2. **Nighttime Operation**: Requires auxiliary vehicle high-beam illumination or active infrared road floodlights for camera bounding.
3. **Severe Off-Axis Camera Tilt**: Mounting pitches $>15^\circ$ require automated horizon calibration using camera vanishing-point estimators.

### 11.2 PMGSY Policy Alignment
These are goals for work under the **Pradhan Mantri Gram Sadak Yojana (PMGSY)**. None has been delivered or trialled:
- Automated generation of road chainage distress logs.
- Estimation of material requirements (cold-mix tonnage, emulsion drums), once depth can be measured.
- Geo-tagged evidence for municipal road maintenance audits and contractor warranty enforcement.

### 11.3 Future Work
- **Stereo & Active LiDAR Fusion**: Integration with solid-state MEMS LiDAR sensors ($<\$100$) to measure depth directly.
- **Edge Fleet Crowdsourcing**: Deploying the lightweight pipeline onto Android/iOS transit buses for continuous municipal road network heat-mapping.
- **Federated Model Learning**: Privacy-preserving decentralized fine-tuning across vehicle fleets navigating distinct regional soil and pavement conditions.

---

## 12. Conclusion

The EPICS DSN3099 **CAVIS** project delivers a working research prototype for rural road safety. It detects potholes in images and, separately, in vibration, and estimates distance and width when the camera is measured. Depth from one photo did not hold up against laser-measured potholes, so severity and repair quantities are left out until depth can be measured. It has not been trialled in the field.

---
*Report compiled autonomously by Antigravity AI for EPICS DSN3099 Project Review.*
