
from multiprocessing.util import debug
import os
from re import search
import cv2
import torch
import torch.nn as nn
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from torchvision import transforms
from PIL import Image
import timm
import base64
import traceback
import io
import math
import torchxrayvision as xrv
import skimage.transform

# ─────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# CONFIGURATION & TOGGLES
# ─────────────────────────────────────────────
EFFICIENTNET_PATH = r"models\efficientnet_xray_v2.pth"
CLAVICLE_MODEL_PATH = r"models\clavicle_distance_model.pth"

OUTPUT_DIR = r"outputs"
IMG_SIZE = 224
CLASS_NAMES = ['normal', 'rotated']
PIXEL_SPACING_MM = 0.912

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ─────────────────────────────────────────────
# CLAVICLE DISTANCE REGRESSION MODEL
# ─────────────────────────────────────────────
class ClavicleDistanceRegressor(nn.Module):

    def __init__(self, pretrained=False):
        super().__init__()

        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0
        )

        self.head = nn.Sequential(
            nn.Dropout(0.3),       # 0
            nn.Linear(1280, 512),  # 1
            nn.ReLU(),             # 2
            nn.BatchNorm1d(512),   # 3
            nn.Dropout(0.2),       # 4
            nn.Linear(512, 128),   # 5
            nn.ReLU(),             # 6
            nn.Identity(),         # 7
            nn.Linear(128, 2)      # 8
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)
# ─────────────────────────────────────────────
# MODEL INITIALIZATIONS
# ─────────────────────────────────────────────
efficientnet = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
efficientnet.load_state_dict(torch.load(EFFICIENTNET_PATH, map_location=device))
efficientnet.eval()
efficientnet.to(device)
print("✅ EfficientNet loaded! (Rotation Detection)")
# ─────────────────────────────────────────────
# LOAD CLAVICLE DISTANCE MODEL
# ─────────────────────────────────────────────
print("Loading clavicle distance model...")

clavicle_model = ClavicleDistanceRegressor(pretrained=False)

checkpoint = torch.load(CLAVICLE_MODEL_PATH, map_location=device)

print("\n===== CHECKPOINT TYPE =====")
print(type(checkpoint))

if isinstance(checkpoint, dict):
    print("\n===== CHECKPOINT KEYS =====")
    print(checkpoint.keys())

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

print("\n===== HEAD KEYS =====")
for k in state_dict.keys():
    if k.startswith("head"):
        print(k)

missing, unexpected = clavicle_model.load_state_dict(
    state_dict,
    strict=False
)

print("\n===== LOAD RESULT =====")
print("Missing:", missing)
print("Unexpected:", unexpected)

clavicle_model.eval()
clavicle_model.to(device)

print("✅ Clavicle Distance Model loaded!")

print("Loading TorchXRayVision...")
xrv_model = xrv.baseline_models.chestx_det.PSPNet()
xrv_model.eval()
print("✅ TorchXRayVision loaded! (Landmark Detection)")

# ─────────────────────────────────────────────
# PREPROCESSING & HELPER UTILITIES
# ─────────────────────────────────────────────
efficientnet_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def is_valid_xray(img: Image.Image) -> bool:
    gray = np.array(img.convert("L"))
    mean_brightness = gray.mean()
    std_brightness = gray.std()
    return 20 < mean_brightness < 230 and std_brightness >= 15

def image_to_base64(img_array):
    _, buffer = cv2.imencode('.jpg', img_array)
    return base64.b64encode(buffer).decode('utf-8')



# ─────────────────────────────────────────────
# ANALYSIS & PREDICTION ENGINES
# ─────────────────────────────────────────────
def predict_image(img: Image.Image):
    tensor = efficientnet_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = efficientnet(tensor)
        probs = torch.softmax(output, dim=1)
        confidence = probs.max().item() * 100
        pred_idx = probs.argmax().item()
        return CLASS_NAMES[pred_idx], confidence, probs[0][0].item() * 100, probs[0][1].item() * 100
def predict_clavicle_distances(img: Image.Image):
    """
    Returns:
        left_cm, right_cm
    """

    tensor = efficientnet_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = clavicle_model(tensor).cpu().numpy()[0]

    left_cm = round(max(0.1, float(pred[0])), 2)
    right_cm = round(max(0.1, float(pred[1])), 2)

    return left_cm, right_cm

def detect_landmarks_xrv(img_cv2, is_corrected=False):
    try:
        h_orig, w_orig = img_cv2.shape[:2]
        gray = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2GRAY)
        img_xrv = (gray.astype(np.float32) / 255.0) * 2048 - 1024
        img_xrv = skimage.transform.resize(img_xrv, (512, 512), anti_aliasing=True)
        img_tensor = torch.from_numpy(img_xrv).unsqueeze(0).unsqueeze(0).float().to(device)
        
        with torch.no_grad():
            output = xrv_model(img_tensor)
            landmarks_maps = output[0].detach().cpu().numpy()
            targets = xrv_model.targets
            
            def get_pos(hmap, ow, oh):
                hmap = cv2.resize(hmap, (ow, oh))
                y, x = np.unravel_index(np.argmax(hmap), hmap.shape)
                return int(x), int(y)
            
            landmarks = {}
            for i, label in enumerate(targets):
                ll = label.lower()
                x, y = get_pos(landmarks_maps[i], w_orig, h_orig)
                if "spine" in ll:
                    landmarks["spine_x"], landmarks["spine_y"] = x, y
                elif "left clavicle" in ll:
                    landmarks["clav_lx"], landmarks["clav_ly"] = x, y
                elif "right clavicle" in ll:
                    landmarks["clav_rx"], landmarks["clav_ry"] = x, y
                elif "mediastinum" in ll:
                    landmarks["mediastinum_x"], landmarks["mediastinum_y"] = x, y
                elif "left scapula" in ll:
                    landmarks["left_scapula_x"], landmarks["left_scapula_y"] = x, y
                elif "right scapula" in ll:
                    landmarks["right_scapula_x"], landmarks["right_scapula_y"] = x, y
                elif "left lung" in ll:
                    landmarks["left_lung_x"], landmarks["left_lung_y"] = x, y
                elif "right lung" in ll:
                    landmarks["right_lung_x"], landmarks["right_lung_y"] = x, y

            gray_original = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2GRAY)

# --------------------------------------------------
# Detect spine center from upper mediastinum
# --------------------------------------------------

            y1 = int(h_orig * 0.08)
            y2 = int(h_orig * 0.30)

            upper = gray_original[y1:y2, :]

            clahe = cv2.createCLAHE(clipLimit=3)
            upper = clahe.apply(upper)

            blur = cv2.GaussianBlur(upper, (5,5), 0)

            _, binary = cv2.threshold(
                blur,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            column_strength = np.sum(binary, axis=0)

            center = w_orig // 2

            window = 70

            search = column_strength[
                center-window:center+window]

            spine_x = np.argmax(search) + center -  window
                # If TorchXRay spine looks wrong, estimate it
            if spine_x is None or spine_x < w_orig*0.30 or spine_x > w_orig*0.70:

                cx = w_orig // 2
                margin = w_orig // 5

                strip = gray_original[:, cx-margin:cx+margin]

                clahe = cv2.createCLAHE(
                    clipLimit=2.0,
                    tileGridSize=(8,8)
                )

                strip = clahe.apply(strip)

                _, th = cv2.threshold(
                 strip,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

                sums = np.sum(th, axis=0)

                spine_x = cx-margin + np.argmax(sums)

            spine_x = int(spine_x)

            clav_lx, clav_ly, clav_rx, clav_ry = detect_clavicle_heads(
                gray_original,
                spine_x
            )

            # -----------------------------------
# Convert image coordinates to
# patient coordinates (PA X-ray)
# -----------------------------------

            patient_left_x = clav_rx
            patient_left_y = clav_ry

            patient_right_x = clav_lx
            patient_right_y = clav_ly

            mediastinum_y = landmarks.get(
                "mediastinum_y",
                int(h_orig*0.40)
            )

            print("Spine :", spine_x)
            print("Left :", clav_lx, clav_ly)
            print("Right:", clav_rx, clav_ry)

            # -----------------------------
# Save debug image
# -----------------------------
            debug = img_cv2.copy()

            cv2.line(
                debug,
                (spine_x, 0),
                (spine_x, h_orig),
                (0,255,0),
                2
            )

            cv2.circle(debug,(clav_lx,clav_ly),8,(255,0,0),-1)
            cv2.circle(debug,(clav_rx,clav_ry),8,(0,0,255),-1)

            cv2.putText(
                debug,
                "L",
                (clav_lx+10,clav_ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255,0,0),
                2
            )

            cv2.putText(
                debug,
                "R",
                (clav_rx+10,clav_ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,0,255),
                2
            )

            cv2.imwrite(
                os.path.join(
                    OUTPUT_DIR,
                    "debug_landmarks.jpg"
                 ),
                debug
            )

            return {

                "spine_x": spine_x,
                "spine_y": int(h_orig * 0.20),

                "mediastinum_x": landmarks.get(
                "mediastinum_x",
                spine_x
                ),

                "mediastinum_y": mediastinum_y,

                "left_scapula_x": landmarks.get("left_scapula_x"),
                "left_scapula_y": landmarks.get("left_scapula_y"),

                "right_scapula_x": landmarks.get("right_scapula_x"),
                "right_scapula_y": landmarks.get("right_scapula_y"),

                "left_lung_x": landmarks.get("left_lung_x"),
                "left_lung_y": landmarks.get("left_lung_y"),

                "right_lung_x": landmarks.get("right_lung_x"),
                "right_lung_y": landmarks.get("right_lung_y"),

                "spine_top_y": int(h_orig*0.10),
                "spine_bottom_y": int(h_orig*0.85),
                
                "clavicle_left_x": patient_left_x,
                "clavicle_left_y": patient_left_y,

                "clavicle_right_x": patient_right_x,
                "clavicle_right_y": patient_right_y,

                "image_w": w_orig,
                "image_h": h_orig
            }
    except Exception as e:
        print("XRV error:", e)
        return None
    
def detect_clavicle_heads(gray, spine_x):

    h, w = gray.shape

    # Region containing the medial clavicles
    y1 = int(h * 0.12)
    y2 = int(h * 0.42)

    roi = gray[y1:y2, :].copy()
    
    # Improve bone contrast
    clahe = cv2.createCLAHE(
        clipLimit=4.0,
        tileGridSize=(8,8)
    )

    roi = clahe.apply(roi)

    roi = cv2.GaussianBlur(
        roi,
        (3,3),
        0
    )

    cv2.imwrite(
        os.path.join(
            OUTPUT_DIR,
            "01_roi.jpg"
        ),
        roi
    )

        # ------------------------------------------
    # Detect clavicle heads nearest to the spine
    # ------------------------------------------

    edges = cv2.Canny(roi, 40, 120)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=25,
        minLineLength=20,
        maxLineGap=8
    )

    left_candidates = []
    right_candidates = []

    if lines is not None:

        for l in lines:

            x1, y1_, x2, y2_ = l[0]

            # keep only almost-horizontal lines
            angle = abs(np.degrees(np.arctan2(y2_ - y1_, x2 - x1)))

            if angle > 25:
                continue

            # midpoint
            mx = (x1 + x2) // 2
            my = (y1_ + y2_) // 2

            # convert back to original image coordinates
            my += y1

            if mx < spine_x:
                left_candidates.append((mx, my))

            else:
                right_candidates.append((mx, my))

    if len(left_candidates) == 0:
        left = (spine_x - 55, int(h * 0.22))
    else:
        left = max(left_candidates, key=lambda p: p[0])

    if len(right_candidates) == 0:
        right = (spine_x + 55, int(h * 0.22))
    else:
        right = min(right_candidates, key=lambda p: p[0])

    debug = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)

    for p in left_candidates:
        cv2.circle(debug, (p[0], p[1]-y1), 3, (255,255,0), -1)

    for p in right_candidates:
        cv2.circle(debug, (p[0], p[1]-y1), 3, (0,255,255), -1)

    cv2.circle(debug, (left[0], left[1]-y1), 8, (255,0,0), -1)
    cv2.circle(debug, (right[0], right[1]-y1), 8, (0,0,255), -1)

    cv2.imwrite(
        os.path.join(
            OUTPUT_DIR,
            "02_candidates.jpg"
        ),
        debug
    )

    return left[0], left[1], right[0], right[1]
        

def refine_landmarks_using_regression(
    landmarks,
    left_cm,
    right_cm
):
    """
    Move the detected clavicle heads so that their
    distances from the spine match the regression model.
    """

    spine_x = landmarks["spine_x"]

    pixel_spacing_mm = PIXEL_SPACING_MM

    # convert cm → pixels
    left_px = int((left_cm * 10) / pixel_spacing_mm)
    right_px = int((right_cm * 10) / pixel_spacing_mm)

    landmarks["clavicle_left_x"] = spine_x - left_px
    landmarks["clavicle_right_x"] = spine_x + right_px

    return landmarks

def draw_clavicle_measurements(img, landmarks, save_path):

    vis = img.copy()

    spine_x = landmarks["spine_x"]

    lx = landmarks["clavicle_left_x"]
    ly = landmarks["clavicle_left_y"]

    rx = landmarks["clavicle_right_x"]
    ry = landmarks["clavicle_right_y"]

    # -----------------------------
    # Pixel distances
    # -----------------------------

    left_px = abs(spine_x - lx)
    right_px = abs(rx - spine_x)

    # -----------------------------
    # Convert to cm
    # -----------------------------

    left_cm = round((left_px * PIXEL_SPACING_MM) / 10, 2)
    right_cm = round((right_px * PIXEL_SPACING_MM) / 10, 2)

    # -----------------------------
    # Spine line
    # -----------------------------

    cv2.line(
        vis,
        (spine_x, 40),
        (spine_x, vis.shape[0]-40),
        (0,255,0),
        2
    )

    # -----------------------------
    # Landmark points
    # -----------------------------

    cv2.circle(vis,(lx,ly),8,(255,0,0),-1)
    cv2.circle(vis,(rx,ry),8,(0,0,255),-1)

    # -----------------------------
    # Horizontal measurements
    # -----------------------------

    cv2.line(
        vis,
        (lx,ly),
        (spine_x,ly),
        (255,0,0),
        2
    )

    cv2.line(
        vis,
        (spine_x,ry),
        (rx,ry),
        (0,0,255),
        2
    )

    # -----------------------------
    # Labels
    # -----------------------------

    cv2.putText(
        vis,
        f"{left_cm:.2f} cm",
        (lx-120,ly-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,0,0),
        2
    )

    cv2.putText(
        vis,
        f"{right_cm:.2f} cm",
        (spine_x+20,ry-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,0,255),
        2
    )

    cv2.imwrite(save_path,vis)

    return vis

def visualize_landmarks(img_cv2, landmarks):
    vis = img_cv2.copy()
    spine_x = landmarks["spine_x"]
    lx, ly = landmarks["clavicle_left_x"], landmarks["clavicle_left_y"]
    rx, ry = landmarks["clavicle_right_x"], landmarks["clavicle_right_y"]
    
    medial_left_x = int(lx + (spine_x - lx) * 0.90)
    medial_right_x = int(rx - (rx - spine_x) * 0.90)
    avg_clav_y = int((ly + ry) / 2)

    cv2.line(vis, (spine_x, ly), (lx, ly), (0, 255, 255), 2)
    cv2.line(vis, (spine_x, ry), (rx, ry), (255, 255, 0), 2)

    points = [
        ("Spine", spine_x, img_cv2.shape[0] // 2),
        ("L-Clav", lx, ly),
        ("R-Clav", rx, ry),
        ("L-Med", medial_left_x, avg_clav_y),
        ("R-Med", medial_right_x, avg_clav_y)
    ]
    
    for name, x, y in points:
        cv2.circle(vis, (x, y), 8, (0, 255, 0) if "Med" not in name else (0, 255, 255), -1)
        cv2.putText(vis, name, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
    return vis

def calculate_correction_angle(left_cm, right_cm):

    diff = left_cm - right_cm

    avg = (left_cm + right_cm) / 2.0

    rotation_ratio = abs(diff) / max(avg, 0.01)

    if abs(diff) < 0.2:
        direction = "None"
        severity = "None"
        angle = 0.0

    else:

        if diff > 0:
            direction = "Right Rotation"
        else:
            direction = "Left Rotation"

        angle = min(abs(diff) * 4.0, 15.0)

        if abs(diff) < 0.5:
            severity = "Mild"
        elif abs(diff) < 1.5:
            severity = "Moderate"
        else:
            severity = "Severe"

    return (
        round(angle,2),
        round(left_cm,2),
        round(right_cm,2),
        round(rotation_ratio,3),
        direction,
        severity
    )

def calculate_mediastinal_shift(lm):
    spine_x = lm["spine_x"]
    mediastinum_x = lm.get("mediastinum_x")
    if mediastinum_x is None: return 0, "Unknown"
    
    shift = abs(mediastinum_x - spine_x)
    status = "Normal" if shift < 20 else "Mild Shift" if shift < 40 else "Significant Shift"
    return shift, status

def calculate_scapular_position(lm):
    ls_x, rs_x = lm.get("left_scapula_x"), lm.get("right_scapula_x")
    ll_x, rl_x = lm.get("left_lung_x"), lm.get("right_lung_x")
    if None in [ls_x, rs_x, ll_x, rl_x]: return "Unknown"
    
    avg_overlap = (abs(ls_x - ll_x) + abs(rs_x - rl_x)) / 2
    return "Good Retraction" if avg_overlap > 100 else "Acceptable" if avg_overlap > 40 else "Scapula Overlapping Lung Field"

def geometry_decision(angle, rotation_ratio):
    return "rotated" if rotation_ratio > 0.15 else "normal"

# ─────────────────────────────────────────────
# GEOMETRIC WARPING ALIGNMENT PIPELINE
# ─────────────────────────────────────────────
def anatomical_warp_correction(img_cv2, left_cm, right_cm):

    h, w = img_cv2.shape[:2]

    center = w // 2

    difference = left_cm - right_cm

    # Convert cm difference into pixel shift
    shift = difference * 20.0

    map_x = np.zeros((h, w), np.float32)
    map_y = np.zeros((h, w), np.float32)

    for y in range(h):

        for x in range(w):

            if x < center:

                alpha = (center - x) / center

                map_x[y, x] = x + shift * alpha

            else:

                alpha = (x - center) / center

                map_x[y, x] = x - shift * alpha

            map_y[y, x] = y

    corrected = cv2.remap(
        img_cv2,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return corrected
# ─────────────────────────────────────────────
# MAIN ROUTE ENDPOINT
# ─────────────────────────────────────────────
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        img_pil = Image.open(io.BytesIO(contents)).convert("RGB")

        if not is_valid_xray(img_pil):
            return JSONResponse({
                "valid": False,
                "message": "Please upload a valid chest X-ray image."
            })

        # ---------------------------------------------------
        # CNN ROTATION DETECTION
        # ---------------------------------------------------
        cnn_class, cnn_conf, normal_conf, rotated_conf = predict_image(img_pil)

        # Regression model (display only)
        model_left_cm, model_right_cm = predict_clavicle_distances(img_pil)

        print(
            f"\n[Regression Model] "
            f"Left: {model_left_cm} cm | "
            f"Right: {model_right_cm} cm"
        )

        cnn_signal = 1 if cnn_class == "rotated" else 0

        # ---------------------------------------------------
        # CONVERT IMAGE
        # ---------------------------------------------------
        img_cv2 = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        h, w = img_cv2.shape[:2]

        # ---------------------------------------------------
        # LANDMARK DETECTION
        # ---------------------------------------------------
        landmarks = detect_landmarks_xrv(img_cv2)

        if landmarks is not None:

            landmarks = refine_landmarks_using_regression(
                landmarks,
                model_left_cm,
                model_right_cm
            )

        if landmarks is None:
            landmarks = {
                "spine_x": w // 2,
                "spine_top_y": int(h * 0.1),
                "spine_bottom_y": int(h * 0.85),
                "clavicle_left_x": int(w * 0.30),
                "clavicle_left_y": int(h * 0.20),
                "clavicle_right_x": int(w * 0.70),
                "clavicle_right_y": int(h * 0.20),
                "image_w": w,
                "image_h": h,
            }

        # ---------------------------------------------------
        # DEBUG VISUALIZATION
        # ---------------------------------------------------
        debug_img = visualize_landmarks(img_cv2, landmarks)

        draw_clavicle_measurements(
            img_cv2,
            landmarks,
            os.path.join(OUTPUT_DIR, "before_correction.jpg")
        )

        cv2.imwrite(
            os.path.join(OUTPUT_DIR, "debug_landmarks.jpg"),
            debug_img
        )

        # ---------------------------------------------------
        # GEOMETRIC ANALYSIS
        # ---------------------------------------------------
        angle, left_cm, right_cm, rotation_ratio, direction, severity = calculate_correction_angle(
            model_left_cm,
            model_right_cm
        )

        mediastinal_shift, mediastinal_status = \
            calculate_mediastinal_shift(landmarks)

        scapular_status = calculate_scapular_position(landmarks)

        geo_class = geometry_decision(angle, rotation_ratio)

        final_status = (
            "ROTATED"
            if geo_class == "rotated"
            or (cnn_signal == 1 and cnn_conf > 70)
            else "NORMAL"
        )

        corrected_b64 = None
        post_left_cm = left_cm
        post_right_cm = right_cm

        # ---------------------------------------------------
        # CORRECTION
        # ---------------------------------------------------
        if final_status == "ROTATED" and rotation_ratio > 0.15:

    # Perform correction
            corrected_cv2 = anatomical_warp_correction(
                img_cv2,
                model_left_cm,
                model_right_cm
            )

        # Detect landmarks again on corrected image
            corrected_landmarks = detect_landmarks_xrv(
            corrected_cv2,
            is_corrected=True
            )

            if corrected_landmarks is None:
                corrected_landmarks = landmarks

            draw_clavicle_measurements(
                corrected_cv2,
                corrected_landmarks,
                os.path.join(OUTPUT_DIR, "after_correction.jpg")
            )

            # Until we have a better landmark detector, use the regression
# prediction as the pre-correction measurement.

            post_left_cm = model_left_cm
            post_right_cm = model_right_cm

            corrected_b64 = image_to_base64(corrected_cv2)

            cv2.imwrite(
                os.path.join(
                OUTPUT_DIR,
                f"corrected_{file.filename}"
            ),
            corrected_cv2
        )

        else:

            print("\n" + "═" * 50)
            print(" ✅ ALIGNMENT WITHIN NORMAL MARGINS — SKIPPING WARP")
            print(
                f" Left Clavicle: {left_cm} cm | "
                f"Right Clavicle: {right_cm} cm"
            )
            print("═" * 50 + "\n")

        # ---------------------------------------------------
        # RESPONSE
        # ---------------------------------------------------
        return JSONResponse({
            "valid": True,
            "final_prediction": final_status,
            "geometry_prediction": geo_class,
            "normal_conf": round(normal_conf, 1),
            "rotated_conf": round(rotated_conf, 1),
            "mediastinal_shift": mediastinal_shift,
            "mediastinal_status": mediastinal_status,
            "scapular_status": scapular_status,
            "status": final_status,
            "direction": direction,
            "severity": severity,
            "angle": angle,
            "rotation_ratio": rotation_ratio,
            "left_cm": left_cm,
            "right_cm": right_cm,
            "post_corrected_left_cm": post_left_cm,
            "post_corrected_right_cm": post_right_cm,
            "original_img": image_to_base64(img_cv2),
            "corrected_img": (
                corrected_b64
                if corrected_b64
                else image_to_base64(img_cv2)
            )
        })

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()

        return JSONResponse({
            "valid": False,
            "message": f"Error: {str(e)}"
        })
    
    
@app.get("/")
def root():
    return {"message": "✅ Chest X-Ray Analysis API is running!"}