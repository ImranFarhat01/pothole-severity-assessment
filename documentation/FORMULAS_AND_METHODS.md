# Mathematical Formulation & Algorithmic Methods Reference
**EPICS DSN3099 — Rural Road Condition & Cavity Safety Mapper**  
*Comprehensive summary of all mathematical models, physical governing equations, loss functions, computer vision transforms, and civil engineering constraints written for the system.*

> **Status, December 2026.** This describes the November 2026 design, not what the app does today. Later checks changed several parts:
> - **Depth and severity from one photo do not work.** On 78 laser-measured potholes the depth formula was no better than a plain guess, so the app gives no severity, repair quantities or safe speed.
> - **Fusion and the quarter-car model are not used by the app.** No camera and vibration data were recorded together. The fusion model was trained on simulated sensor inputs.
> - **Distance and width hold up** when the camera height and tilt are measured.
>
> Current results are in the [README](../README.md#results), and the depth tests in [depth_validation](../depth_validation/README.md).

---

## 1. Vision & Spatial Detection Engine (`pothole_detection_pipeline`)

### 1.1 Object Detection Backbone & Loss Formulation
The detection network utilizes a decoupled anchor-free YOLOv8s architecture trained across 3,013 Indian road scene annotations for 25 epochs. The total optimization loss $\mathcal{L}_{\text{total}}$ is a composite of three loss functions:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}} + \lambda_{\text{cls}} \mathcal{L}_{\text{VFL}}$$

Where:
* **Complete Intersection over Union ($\mathcal{L}_{\text{CIoU}}$)** enforces scale, overlap, and aspect ratio consistency:
  $$\mathcal{L}_{\text{CIoU}} = 1 - \text{IoU} + \frac{\rho^2(b, b^{\text{gt}})}{c^2} + \alpha v$$
  $$v = \frac{4}{\pi^2} \left( \arctan\frac{w^{\text{gt}}}{h^{\text{gt}}} - \arctan\frac{w}{h} \right)^2, \quad \alpha = \frac{v}{(1 - \text{IoU}) + v}$$
  * $\rho(b, b^{\text{gt}})$: Euclidean distance between bounding box centers.
  * $c$: Diagonal length of the smallest enclosing bounding box.
* **Distribution Focal Loss ($\mathcal{L}_{\text{DFL}}$)** models bounding box coordinates as continuous probability distributions over discrete bins to account for indistinct boundary edges on degraded asphalt.
* **Classification Loss ($\mathcal{L}_{\text{cls}}$)** scores whether a box holds a pothole. The formula above writes it as varifocal loss (VFL); the Ultralytics YOLOv8 code used here trains with binary cross-entropy.

### 1.2 Pinhole Camera Frustum & Metric Scaling
To translate 2D pixel coordinates into real-world metric dimensions (centimeters), pinhole perspective projection is applied under an assumed horizontal field of view ($\text{FOV}_H = 70^\circ \approx 1.2217\text{ rad}$):

* **Normalized Focal Length ($F_{\text{norm}}$)**:
  $$F_{\text{norm}} = \frac{1}{2 \cdot \tan\left(\frac{\text{FOV}_H}{2}\right)} \approx \frac{1}{2 \cdot \tan(0.61086)} \approx 0.7141$$
* **Ground distance ($Z$)**, from the bottom edge of the box $y_b$:
  $$Z = \frac{f_v \cdot H_{\text{cam}}}{y_b - y_h}, \quad f_v = F_{\text{norm}} \cdot \frac{W_{\text{img}}}{H_{\text{img}}}$$
* **Width and length**, with $y_t$ the top edge of the box:
  $$W_{\text{phys}} = \frac{w_{\text{norm}} \cdot Z}{F_{\text{norm}}} \times 100 \quad [\text{cm}], \quad L_{\text{phys}} = \left( \frac{f_v \cdot H_{\text{cam}}}{y_t - y_h} - Z \right) \times 100 \quad [\text{cm}]$$
  The camera height $H_{\text{cam}} = 1.25\text{ m}$, horizon $y_h = 0.45$ and field of view are assumed values, not a calibration, so the app now lets the user set the camera. $w_{\text{norm}}$ is a fraction of image width; $y_b$, $y_t$ and $y_h$ are fractions of image height. Implemented in `road_geometry.py`.
* **Depth prior**, $W$ and $L$ in metres. This is a hand-chosen formula. Checked in December 2026 on 78 laser-measured potholes (CARD), it was off by 1.19 cm, no better than a plain guess (1.06 cm):
  $$\hat{D} = \text{clip}\left( 3.2 \sqrt{W} \left( \frac{W}{L} \right)^{0.2}, \ 1.2, \ 12.0 \right) \quad [\text{cm}]$$
* **Projected Surface Area ($A_{\text{surface}}$)**:
  $$A_{\text{rect}} = W_{\text{phys}} \times L_{\text{phys}} \quad [\text{cm}^2], \quad A_{\text{ellip}} = \frac{\pi}{4} \cdot W_{\text{phys}} \cdot L_{\text{phys}} \quad [\text{cm}^2]$$

---

## 2. Monocular Depth & Photometric Cavity Analysis (`pothole_depth_pipeline_v2`)

### 2.1 Dense Depth Estimation
The pipeline employs MiDaS DPT-Hybrid (Dense Prediction Transformer) with a multi-scale vision transformer backbone that outputs continuous disparity maps $\mathcal{D}(u, v)$.
* **Relative Inverse Disparity**:
  $$d_{\text{rel}}(u, v) = \frac{1}{\mathcal{D}(u, v) + \epsilon}$$

### 2.2 Relative Depth Differential & Ratio
Within the extracted cavity bounding box $\Omega_{\text{cavity}}$ and local road perimeter datum $\Omega_{\text{datum}}$:
* **Optical Relative Depth Drop ($\Delta d_{\text{midas}}$)**:
  $$\Delta d_{\text{midas}} = \text{percentile}_{90}\left(d_{\text{rel}} \in \Omega_{\text{cavity}}\right) - \text{percentile}_{10}\left(d_{\text{rel}} \in \Omega_{\text{cavity}}\right)$$
* **Relative Depth Ratio ($\mathcal{R}_{\text{midas}}$)**:
  $$\mathcal{R}_{\text{midas}} = \frac{\bar{d}_{\text{cavity}} + 1.0}{\bar{d}_{\text{datum}} + 1.0}$$

### 2.3 Photometric Luminance Cavity Drop ($\Delta \mathcal{L}_{\text{lum}}$)
Road cavities produce a distinct photometric shadow profile due to ambient light occlusion. Converting BGR to grayscale luminance $I(u, v) = 0.299R + 0.587G + 0.114B$:
$$\Delta \mathcal{L}_{\text{lum}} = \text{clip}\left( \frac{\bar{I}_{\text{datum}} - \bar{I}_{\text{cavity}}}{\bar{I}_{\text{datum}} + 10^{-4}}, \ 0.05, \ 0.70 \right)$$
This index measures how dark the inside is compared with the road. It has not been shown to follow depth.

---

## 3. In-Vehicle Accelerometer & Vehicle Dynamics (`pothole_sensor_depth_engine`)

### 3.1 Two-Degree-of-Freedom Quarter-Car Dynamic Model
When a vehicle wheel traverses a pothole, the road profile elevation $z_r(t)$ induces coupled dynamic excitation in the unsprung wheel assembly ($m_u$) and sprung chassis mass ($m_s$):

$$m_s \ddot{z}_s(t) + c_s (\dot{z}_s - \dot{z}_u) + k_s (z_s - z_u) = 0$$
$$m_u \ddot{z}_u(t) + c_s (\dot{z}_u - \dot{z}_s) + k_s (z_u - z_s) + k_t (z_u - z_r) = 0$$

* $m_s$: Sprung chassis mass per wheel ($\sim 320\text{ kg}$)
* $m_u$: Unsprung wheel/hub mass ($\sim 45\text{ kg}$)
* $k_s$: Suspension spring stiffness ($28,000\text{ N/m}$)
* $c_s$: Shock absorber damping coefficient ($1,400\text{ N}\cdot\text{s/m}$)
* $k_t$: Radial tire pneumatic stiffness ($190,000\text{ N/m}$)
* $z_r(t)$: Road excitation profile (pothole cavity depth)

### 3.2 Kinematic Shock Metrics
From continuous vertical acceleration $a_z(t)$ sampled at sampling frequency $f_s$:
* **Peak-to-Peak Shock ($a_{\text{ptp}}$)**:
  $$a_{\text{ptp}} = \max(a_z) - \min(a_z) \quad [g]$$
* **Root Mean Square Acceleration ($a_{\text{rms}}$)**:
  $$a_{\text{rms}} = \sqrt{\frac{1}{N} \sum_{i=1}^N a_{z,i}^2} \quad [g]$$
* **RMS Vertical Jerk Rate ($\text{Jerk}_{\text{rms}}$)**:
  $$\text{Jerk}_{\text{rms}} = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N-1} \left( \frac{a_{z, i+1} - a_{z, i}}{\Delta t} \right)^2} \quad [g/\text{s}]$$

### 3.3 Dynamic Suspension Inversion Depth ($D_{\text{qc}}$)
A linear formula with hand-chosen constants. It has not been checked against measured depths. In the CARD data, deeper potholes did not shake the car more:
$$D_{\text{qc}} = \text{clip}\left( 1.15 + 4.90 \cdot a_{\text{ptp}}, \ 0.90\text{ cm}, \ 11.00\text{ cm} \right) \quad [\text{cm}]$$

### 3.4 Kinetic Energy Dissipation ($E_{\text{kinetic}}$)
The mechanical strain energy absorbed by the suspension coil spring during cavity deflection:
$$E_k = \frac{1}{2} k_s \left( \frac{D_{\text{qc}}}{100} \right)^2 \quad [\text{Joules}]$$

---

## 4. Tri-Branch Multimodal Fusion Engine (`multimodal_fusion_pipeline`)

> An experiment on simulated sensor inputs. The app does not use it.

### 4.1 Feature Vector Representation
Each detected road distress entity is converted into a 10-dimensional multimodal feature vector $\mathbf{x} \in \mathbb{R}^{10}$:
$$\mathbf{x} = \Big[ w_{\text{bbox}}, \ h_{\text{bbox}}, \ \text{Area}_{\text{box}}, \ \Delta d_{\text{midas}}, \ \mathcal{R}_{\text{midas}}, \ \Delta \mathcal{L}_{\text{lum}}, \ a_{\text{ptp}}, \ a_{\text{rms}}, \ \text{Jerk}_{\text{rms}}, \ D_{\text{qc}} \Big]^T$$

Features are standardized via Z-score scaling against the training distribution:
$$\mathbf{z} = \frac{\mathbf{x} - \boldsymbol{\mu}}{\boldsymbol{\sigma}}$$

### 4.2 Depth Regression Formulation
The formula depth is predicted through an ensemble of Gradient Boosted Decision Trees and Ridge Regression:
$$\hat{D}_{\text{fused}} = \sum_{m=1}^M \gamma_m f_m(\mathbf{z})$$
* **Loss Criterion (Huber / MSE)**:
  $$\mathcal{L}_{\delta}(y, \hat{y}) = \begin{cases} \frac{1}{2}(y - \hat{y})^2, & |y - \hat{y}| \le \delta \\ \delta |y - \hat{y}| - \frac{1}{2}\delta^2, & \text{otherwise} \end{cases}$$
* **Agreement with the depth formula on the 427-sample split** (not accuracy on real potholes, see 4.3):
  * Mean Absolute Error: $\text{MAE} = 0.1758\text{ cm}$
  * Coefficient of Determination: $R^2 = 0.9576$
  * Threshold Accuracy: $\Delta_{1.25} = 99.77\%$

### 4.3 Severity Tier Classification
Pothole severity is mapped into 3 classes. The app does not give severity, because depth is not measured:
$$\mathcal{C}(\hat{D}) = \begin{cases} 
\text{Tier 1 (Minor Severity)}, & \hat{D}_{\text{fused}} < 2.5\text{ cm} \\ 
\text{Tier 2 (Moderate Severity)}, & 2.5\text{ cm} \le \hat{D}_{\text{fused}} < 5.0\text{ cm} \\ 
\text{Tier 3 (Critical Hazard)}, & \hat{D}_{\text{fused}} \ge 5.0\text{ cm} 
\end{cases}$$
Agreement with the formula tiers on the 427-sample split: $91.10\%$. The thresholds used to make those labels are 3.2 cm and 6.5 cm, not the 2.5 cm and 5.0 cm shown above, which are the IRC:82-2015 size classes.

> **What these numbers mean.** The target depth is the formula in the camera geometry section, and the sensor and segmentation inputs were simulated from it. The scores show that the model can recover that formula. They are not accuracy on real potholes. Three box measurements alone reach 97.4% on the same split.

---

## 5. 3D Bathymetry & Photogrammetric Mesh Reconstruction (`pothole_3d_reconstruction`)

> The shape below is a drawing rule, not a measurement. The current app uses a simpler bowl shape (`pothole_3d.py`) and marks the view as an illustration unless a measured depth is typed in.

### 5.1 Multi-Spectral Cavity Segmentation
Color contrast is segmented in CIE-LAB and HSV color spaces to outline the dark area inside the box, which is taken as the pothole:
$$\mathcal{M}_{\text{cavity}}(u, v) = \left( L^*(u, v) < L^*_{\text{thresh}} \right) \lor \left( V(u, v) < V_{\text{thresh}} \land S(u, v) > S_{\text{min}} \right)$$
Followed by morphological opening and closing with an elliptical structuring element $K_{5 \times 5}$:
$$\mathcal{M} = (\mathcal{M}_{\text{cavity}} \oplus K) \ominus K$$

### 5.2 Euclidean Distance Transform ($L_2$)
For every pixel $(x, y)$ inside the binary mask $\mathcal{M}$, the distance to the nearest intact road pavement edge is calculated:
$$\mathcal{D}(x, y) = \min_{(u, v) \notin \mathcal{M}} \sqrt{(x - u)^2 + (y - v)^2}$$
Normalized to unit scale:
$$\mathcal{D}_{\text{norm}}(x, y) = \frac{\mathcal{D}(x, y)}{\max_{(u, v)} \mathcal{D}(u, v)}$$

### 5.3 Tensile Asphalt Shear-Cliff Fracture Profile
The November version drew a steep drop at the rim and a flat floor. The constants were chosen by hand, not taken from measured potholes:
$$S(x, y) = \begin{cases} 
0.0, & (x, y) \notin \mathcal{M} \quad (\text{Level Road Bed Datum}) \\ 
0.45 + 0.55 \cdot \left[ \mathcal{D}_{\text{norm}}(x, y) \right]^{0.40}, & (x, y) \in \mathcal{M} \quad (\text{Shear Fracture Drop})
\end{cases}$$
* $0.45$: Immediate 45% depth drop at the fracture rim boundary (top $3\text{--}4\text{ cm}$ wearing course delamination).
* The exponent $0.40$ gives a flat-bottomed shape.

### 5.4 High-Frequency Aggregate Roughness
The stone-matrix texture of exposed road sub-base is synthesized from high-pass spatial filtering of the grayscale camera feed:
$$\eta(x, y) = G_{\sigma=1.0} * \left( \frac{I(x, y) - \text{Blur}(I)}{255.0} \right) \cdot \lambda_{\text{rough}}$$
* **Composite Surface Elevation Datum ($Z(x, y)$)**:
  $$Z(x, y) = - \left( \hat{D}_{\text{fused}} \cdot S(x, y) \cdot [1 + \lambda_{\text{crevice}} \cdot \eta(x, y)] \right) + \text{Noise}_{\text{road}}(x, y)$$
  * For $(x, y) \notin \mathcal{M}$, $Z(x, y) \approx 0.0\text{ cm}$ (Level road datum with $\pm 0.03\text{ cm}$ micro-texture).
  * For $(x, y) \in \mathcal{M}$, $Z(x, y) \le 0.0\text{ cm}$ descending to $-\hat{D}_{\text{fused}}$.

### 5.5 Volumetric Numerical Integration
The cavity volume $V_{\text{cavity}}$ is evaluated using 2D discrete Riemann summation across the grid coordinates $\Delta x \cdot \Delta y$:
$$V_{\text{cavity}} = \sum_{i=1}^{N_x} \sum_{j=1}^{N_y} |Z(x_i, y_j)| \cdot \Delta x \cdot \Delta y \times 10^{-3} \quad [\text{Liters}]$$

### 5.6 3D Aspect Ratio Scaling
To eliminate vertical distortion in interactive Plotly 3D visualizers, the vertical $Z$-axis aspect ratio is dynamically constrained:
$$Z_{\text{ratio}} = \max\left( 0.20, \ \min\left( 0.50, \ \frac{\hat{D}_{\text{fused}}}{W_{\text{pad}}} \times 3.5 \right) \right)$$
$$\text{Aspect Ratio} = \left( 1.0, \ \frac{L_{\text{pad}}}{W_{\text{pad}}}, \ Z_{\text{ratio}} \right)$$

---

## 6. Civil & Structural Engineering Constraints (IRC:82:2015 & ASTM D6433)

> Sections 6.2 to 6.6 need a measured depth. The app no longer shows repair quantities, suspension risk or a safe speed. The limits in 6.5 and 6.6 were chosen by hand, have no source or test behind them, and must not be used as driving advice.

### 6.1 Pothole Depth Classes
IRC:82-2015 (*Code of Practice for Maintenance of Bituminous Road Surfaces*), clause 7.5.3.4, groups potholes by depth:
* **Small**: up to 25 mm
* **Medium**: 25 to 50 mm
* **Large**: more than 50 mm

### 6.2 Step-Cut Box Geometry (project rule of thumb)
Potholes are normally cut to a rectangle with vertical faces before patching. The November dashboard added 15 cm to the estimated width and length. These margins are the project's own and are not quoted from IRC:82:
$$W_{\text{box}} = W_{\text{pothole}} + 15.0\text{ cm}$$
$$L_{\text{box}} = L_{\text{pothole}} + 15.0\text{ cm}$$
$$D_{\text{box}} = \max\left( D_{\text{fused}} + 1.0\text{ cm}, \ 4.0\text{ cm} \right)$$

* **Box Excavation Volume ($V_{\text{box}}$)**:
  $$V_{\text{box}} = \frac{W_{\text{box}} \times L_{\text{box}} \times D_{\text{box}}}{1000} \quad [\text{Liters}]$$

### 6.3 Dense Bituminous Cold-Mix Patch Mass & Bag Count
Standard compacted dense bituminous macadam (DBM) exhibits a compacted density of $\rho = 2.35\text{ kg/L}$. An allowance factor of $+18\%$ ($\kappa_{\text{shrink}} = 0.18$) is incorporated to account for loose uncompacted volume reduction under roller passes:
$$M_{\text{patch}} = V_{\text{box}} \times \rho_{\text{asphalt}} \times (1 + \kappa_{\text{shrink}}) = V_{\text{box}} \times 2.35 \times 1.18 \quad [\text{kg}]$$
* **Standard 25 kg Bag Count ($N_{\text{bags}}$)**:
  $$N_{\text{bags}} = \left\lceil \frac{M_{\text{patch}}}{25.0} \right\rceil$$

### 6.4 Tack Coat Emulsion Volume
A rapid-setting cationic bitumen emulsion (RS-1 per IS:8887) must be sprayed onto the excavated bed and vertical walls at a rate of $R_{\text{tack}} = 0.25\text{ to }0.30\text{ kg/m}^2$:
$$A_{\text{tack}} = \frac{W_{\text{box}} \cdot L_{\text{box}}}{10000} + \frac{2 \cdot (W_{\text{box}} + L_{\text{box}}) \cdot D_{\text{box}}}{10000} \quad [\text{m}^2]$$
$$M_{\text{tack}} = A_{\text{tack}} \times 0.30 \quad [\text{kg}]$$

### 6.5 Dynamic Suspension Travel Stroke Consumption
Standard passenger vehicle suspensions possess an available downward bump-stop travel envelope of $H_{\text{stop}} = 7.5\text{ cm}$. At vehicle velocity $v_x$ (km/h):
$$\Delta z_{\text{dyn}} = \min\left( 7.5\text{ cm}, \ D_{\text{fused}} \cdot \left[ \frac{v_x}{40.0} \right]^{0.42} \right)$$
$$\text{Stroke Consumption Pct} = \min\left( 100\%, \ \frac{\Delta z_{\text{dyn}}}{7.5} \times 100\% \right)$$
* $> 85\%$: Critical bottoming-out hazard (strut damage, loss of steering control).
* $55\text{--}85\%$: Moderate suspension fatigue and damper heating.
* $< 55\%$: Safe compliance range.

### 6.6 Tire Blowout Safe Speed Ceiling ($V_{\text{safe}}$)
Tire sidewall pinch and rim deformation scale non-linearly with impact kinetic energy:
$$V_{\text{safe}} = \max\left( 15.0\text{ km/h}, \ \min\left( 80.0\text{ km/h}, \ 40.0 \cdot \frac{4.2}{\max(D_{\text{fused}}, 1.0)} \right) \right)$$
* If $v_x > V_{\text{safe}} + 10\text{ km/h}$: **Severe Blowout Hazard** (sidewall shear, rim cracking).
* If $v_x > V_{\text{safe}}$: **Moderate Rim Impact Risk**.
* If $v_x \le V_{\text{safe}}$: Safe operational velocity.
