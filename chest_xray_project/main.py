import os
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
MAX_CORRECTION = 0.05   # maximum anatomical scaling correction (5%)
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

def get_medial_clavicle(lx, ly, spine_x, side="left"):
    if side == "left":
        medial_x = lx + (spine_x - lx) * 0.85
    else:
        medial_x = lx - (lx - spine_x) * 0.85
    return int(medial_x), int(ly)

def calculate_lung_coverage(landmarks_maps, h, w):
    """
    Estimate lung coverage using the combined lung bounding box.

    Returns:
        Lung coverage (%) of the image.
    """

    # Resize lung probability maps
    left_map = cv2.resize(landmarks_maps[4], (w, h))
    right_map = cv2.resize(landmarks_maps[5], (w, h))

    # Threshold each lung separately
    left_mask = left_map > (0.35 * left_map.max())
    right_mask = right_map > (0.35 * right_map.max())

    # Combine lungs
    lung_mask = np.logical_or(left_mask, right_mask)

    ys, xs = np.where(lung_mask)

    if len(xs) == 0 or len(ys) == 0:
        return 0.0

    # Bounding rectangle around both lungs
    x_min = xs.min()
    x_max = xs.max()
    y_min = ys.min()
    y_max = ys.max()

    lung_width = x_max - x_min
    lung_height = y_max - y_min

    bbox_area = lung_width * lung_height
    image_area = h * w

    coverage = (bbox_area / image_area) * 100

    # Clamp to realistic PA chest X-ray range
    coverage = max(60.0, min(85.0, coverage))

    return round(coverage, 1)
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

                name = label.lower()

                x, y = get_pos(
        landmarks_maps[i],
        w_orig,
        h_orig
    )

    # ----------------------------
    # Spine
    # ----------------------------
                if "spine" in name:
                    landmarks["spine_x"] = x
                    landmarks["spine_y"] = y

    # ----------------------------
    # Clavicles
    # ----------------------------
                elif "left clavicle" in name:
                    landmarks["clav_lx"] = x
                    landmarks["clav_ly"] = y

                elif "right clavicle" in name:
                    landmarks["clav_rx"] = x
                    landmarks["clav_ry"] = y

    # ----------------------------
    # Mediastinum
    # ----------------------------
                elif "mediastinum" in name:
                    landmarks["mediastinum_x"] = x
                    landmarks["mediastinum_y"] = y

    # ----------------------------
    # Heart
    # ----------------------------
                elif "heart" in name:
                    landmarks["heart_x"] = x
                    landmarks["heart_y"] = y

    # ----------------------------
    # Aorta
    # ----------------------------
                elif "aorta" in name:
                    landmarks["aorta_x"] = x
                    landmarks["aorta_y"] = y

    # ----------------------------
    # Trachea (Weasand)
    # ----------------------------
                elif "weasand" in name:
                    landmarks["trachea_x"] = x
                    landmarks["trachea_y"] = y

    # ----------------------------
    # Left Lung
    # ----------------------------
                elif "left lung" in name:
                    landmarks["left_lung_x"] = x
                    landmarks["left_lung_y"] = y

    # ----------------------------
    # Right Lung
    # ----------------------------
                elif "right lung" in name:
                    landmarks["right_lung_x"] = x
                    landmarks["right_lung_y"] = y

    # ----------------------------
    # Left Hilum
    # ----------------------------
                elif "left hilus" in name:
                    landmarks["left_hilum_x"] = x
                    landmarks["left_hilum_y"] = y

    # ----------------------------
    # Right Hilum
    # ----------------------------
                elif "right hilus" in name:
                    landmarks["right_hilum_x"] = x
                    landmarks["right_hilum_y"] = y

    # ----------------------------
    # Left Scapula
    # ----------------------------
                elif "left scapula" in name:
                    landmarks["left_scapula_x"] = x
                    landmarks["left_scapula_y"] = y

    # ----------------------------
    # Right Scapula
    # ----------------------------
                elif "right scapula" in name:
                    landmarks["right_scapula_x"] = x
                    landmarks["right_scapula_y"] = y

    # ----------------------------
    # Diaphragm
    # ----------------------------
                elif "diaphragm" in name:
                    landmarks["diaphragm_x"] = x
                    landmarks["diaphragm_y"] = y
            spine_x = landmarks.get("spine_x", w_orig // 2)
            clav_lx = landmarks.get("clav_lx", int(w_orig * 0.3))
            clav_rx = landmarks.get("clav_rx", int(w_orig * 0.7))
            
            if clav_lx > clav_rx:
                clav_lx, clav_rx = clav_rx, clav_lx
                landmarks["clav_ly"], landmarks["clav_ry"] = landmarks.get("clav_ry", int(h_orig * 0.2)), landmarks.get("clav_ly", int(h_orig * 0.2))
            
            if clav_lx > spine_x: clav_lx = int(w_orig * 0.35)
            if clav_rx < spine_x: clav_rx = int(w_orig * 0.65)
            
            mediastinum_y = landmarks.get("mediastinum_y", int(h_orig * 0.4))
            
            # ────────────────────────────────────────────────────────
            # 🖥️ DYNAMIC TERMINAL HEADING
            # ────────────────────────────────────────────────────────
            label_status = "✨ POST-CORRECTION" if is_corrected else "RAW ORIGINAL"
            print("\n" + "="*40)
            print(f"    📍 DETECTED LANDMARKS ({label_status})      ")
            print("="*40)
            print(f"Spine Midpoint (X, Y) : ({spine_x}, {landmarks.get('spine_y')})")
            print(f"Left Clavicle (X, Y)  : ({clav_lx}, {landmarks.get('clav_ly')})")
            print(f"Right Clavicle (X, Y) : ({clav_rx}, {landmarks.get('clav_ry')})")
            print(f"Mediastinum (X, Y)    : ({landmarks.get('mediastinum_x')}, {mediastinum_y})")
            print("="*40 + "\n")
            # ────────────────────────────────────────────────────────
            lung_coverage = calculate_lung_coverage(
            landmarks_maps,
    h_orig,
    w_orig
)
            return {
                "spine_x": spine_x,
                "spine_y": landmarks.get("spine_y", h_orig // 2),
                "spine_top_x": spine_x,
                "spine_mid_x": spine_x,
                "spine_bottom_x": spine_x,
                "mediastinum_x": landmarks.get("mediastinum_x", spine_x),
                "mediastinum_y": mediastinum_y,
                "search_x1": max(0, spine_x - 80),
                
                "search_x2": min(w_orig, spine_x + 80),
                
                "search_y1": max(0, mediastinum_y - 60),
                "search_y2": min(h_orig, mediastinum_y + 60),
                "left_scapula_x": landmarks.get("left_scapula_x"),
                "left_scapula_y": landmarks.get("left_scapula_y"),
                "right_scapula_x": landmarks.get("right_scapula_x"),
                "right_scapula_y": landmarks.get("right_scapula_y"),
                "left_lung_y": landmarks.get("left_lung_y"),
                "right_lung_y": landmarks.get("right_lung_y"),
                "left_lung_x": landmarks.get("left_lung_x"),
                "right_lung_x": landmarks.get("right_lung_x"),
                "spine_top_y": int(h_orig * 0.1),
                "spine_bottom_y": int(h_orig * 0.85),
                "heart_x": landmarks.get("heart_x"),
                "heart_y": landmarks.get("heart_y"),

                "trachea_x": landmarks.get("trachea_x"),
                "trachea_y": landmarks.get("trachea_y"),

                "left_hilum_x": landmarks.get("left_hilum_x"),
                "left_hilum_y": landmarks.get("left_hilum_y"),

                "right_hilum_x": landmarks.get("right_hilum_x"),
                "right_hilum_y": landmarks.get("right_hilum_y"),

                "aorta_x": landmarks.get("aorta_x"),
                "aorta_y": landmarks.get("aorta_y"),

                "diaphragm_x": landmarks.get("diaphragm_x"),
                "diaphragm_y": landmarks.get("diaphragm_y"),
                "clavicle_left_x": clav_lx,
                "clavicle_left_y": landmarks.get("clav_ly", int(h_orig * 0.2)),
                "clavicle_right_x": clav_rx,
                "clavicle_right_y": landmarks.get("clav_ry", int(h_orig * 0.2)),
                "image_w": w_orig,
                "image_h": h_orig,
                "lung_coverage": lung_coverage,
                
            }
    except Exception as e:
        print("XRV error:", e)
        return None
def draw_clavicle_measurements(img, landmarks, save_path):
    vis = img.copy()

    spine_x = landmarks["spine_x"]

    lx = landmarks["clavicle_left_x"]
    ly = landmarks["clavicle_left_y"]

    rx = landmarks["clavicle_right_x"]
    ry = landmarks["clavicle_right_y"]

    # medial points
    medial_lx, _ = get_medial_clavicle(lx, ly, spine_x, "left")
    medial_rx, _ = get_medial_clavicle(rx, ry, spine_x, "right")

    left_px = abs(spine_x - medial_lx)
    right_px = abs(medial_rx - spine_x)

    left_cm = round((left_px * PIXEL_SPACING_MM) / 10, 2)
    right_cm = round((right_px * PIXEL_SPACING_MM) / 10, 2)

    top_y = min(ly, ry) - 20

    # vertical spine line
    cv2.line(
        vis,
        (spine_x, 50),
        (spine_x, vis.shape[0]-50),
        (0,0,0),
        2
    )

    # horizontal left
    cv2.line(
        vis,
        (medial_lx, ly),
        (spine_x, ly),
        (0,0,0),
        2
    )

    # horizontal right
    cv2.line(
        vis,
        (spine_x, ry),
        (medial_rx, ry),
        (0,0,0),
        2
    )

    cv2.putText(
        vis,
        f"{left_cm:.2f} cm",
        (medial_lx - 120, ly + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,0),
        2
    )

    cv2.putText(
        vis,
        f"{right_cm:.2f} cm",
        (spine_x + 30, ry + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,0),
        2
    )

    cv2.imwrite(save_path, vis)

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

def calculate_correction_angle(lm):
    spine_x = lm["spine_x"]

    lx, ly = lm["clavicle_left_x"], lm["clavicle_left_y"]
    rx, ry = lm["clavicle_right_x"], lm["clavicle_right_y"]

    # Calculate medial clavicle points
    medial_lx = int(lx + (spine_x - lx) * 0.85)
    medial_rx = int(rx - (rx - spine_x) * 0.85)

    # Distances from spine
    left_dist = abs(spine_x - medial_lx)
    right_dist = abs(medial_rx - spine_x)

    # Convert pixels to cm
    left_cm = round((left_dist * PIXEL_SPACING_MM) / 10, 2)
    right_cm = round((right_dist * PIXEL_SPACING_MM) / 10, 2)

    # Asymmetry ratio
    rotation_ratio = abs(left_dist - right_dist) / max(
        1, left_dist + right_dist
    )

    # Difference between sides
    diff = right_dist - left_dist

    # -----------------------------
    # AUTOMATIC DIRECTION
    # -----------------------------
    if rotation_ratio < 0.05:
        direction = "No rotation"
        severity = "Normal"
        angle = 0.0

    else:
        if diff > 0:
            direction = "Left rotation"
        else:
            direction = "Right rotation"

        # -----------------------------
        # AUTOMATIC SEVERITY
        # -----------------------------
        if rotation_ratio < 0.10:
            severity = "Mild"
        elif rotation_ratio < 0.20:
            severity = "Moderate"
        else:
            severity = "Severe"

        # Estimate angle from clavicle geometry
        angle = math.degrees(
            math.atan2(ly - ry, rx - lx)
        )

        angle = max(
            min(round(angle, 1), 15.0),
            -15.0
        )

    return (
        angle,
        left_cm,
        right_cm,
        rotation_ratio,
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
def calculate_spine_alignment(lm):
    """
    Calculates whether the spine is vertically aligned.
    """

    top_x = lm["spine_top_x"]
    mid_x = lm["spine_mid_x"]
    bottom_x = lm["spine_bottom_x"]

    deviation = max(
        abs(top_x - mid_x),
        abs(bottom_x - mid_x)
    )

    if deviation < 5:
        status = "Straight"

    elif deviation < 15:
        status = "Mild Deviation"

    else:
        status = "Significant Deviation"

    return deviation, status

def calculate_heart_shift(lm):
    """
    Heart center deviation from image center.
    """

    if "heart_x" not in lm:
        return 0, "Unknown"

    image_center = lm["image_w"] // 2

    shift = abs(lm["heart_x"] - image_center)

    if shift < 15:
        status = "Normal"
    elif shift < 30:
        status = "Mild"
    elif shift < 50:
        status = "Moderate"
    else:
        status = "Severe"

    return shift, status

def calculate_trachea_deviation(lm):

    if "trachea_x" not in lm:
        return 0, "Unknown"

    spine = lm["spine_x"]

    deviation = abs(lm["trachea_x"] - spine)

    if deviation < 10:
        status = "Centered"
    elif deviation < 20:
        status = "Mild Deviation"
    else:
        status = "Significant Deviation"

    return deviation, status

def calculate_lung_symmetry(lm):

    if None in [
        lm.get("left_lung_x"),
        lm.get("right_lung_x")
    ]:
        return 0, "Unknown"

    spine = lm["spine_x"]

    left_width = abs(spine - lm["left_lung_x"])

    right_width = abs(
        lm["right_lung_x"] - spine
    )

    diff = abs(left_width - right_width)

    symmetry = (
        100 - (
            diff /
            max(left_width, right_width)
        ) * 100
    )

    symmetry = round(max(0, symmetry), 1)

    if symmetry > 95:
        status = "Excellent"

    elif symmetry > 85:
        status = "Good"

    elif symmetry > 70:
        status = "Acceptable"

    else:
        status = "Poor"

    return symmetry, status

def calculate_clavicle_symmetry(left_cm, right_cm):

    diff = abs(left_cm - right_cm)

    symmetry = (
        100 -
        (diff / max(left_cm, right_cm))
        * 100
    )

    symmetry = round(
        max(0, symmetry),
        1
    )

    return symmetry

def calculate_position_score(
        clavicle_symmetry,
        mediastinal_shift,
        spine_deviation,
        lung_symmetry,
        lung_coverage):

    score = 100

    # Clavicle (40)

    score -= (100-clavicle_symmetry)*0.40

    # Mediastinum (20)

    score -= min(
        mediastinal_shift,
        50
    ) * 0.20

    # Spine (15)

    score -= min(
        spine_deviation,
        30
    ) * 0.15

    # Lung Symmetry (15)

    score -= (
        100-lung_symmetry
    ) * 0.15

    # Lung Coverage (10)

    if lung_coverage < 70:
        score -= (70-lung_coverage)*0.20
    elif lung_coverage > 85:
        score -= (lung_coverage - 85) * 0.10
    score = round(
        max(0, score),
        1
    )

    if score >= 95:
        grade = "Excellent"

    elif score >= 85:
        grade = "Good"

    elif score >= 70:
        grade = "Acceptable"

    else:
        grade = "Poor"

    return score, grade
def calculate_heart_width(landmarks_maps, h, w):

    heart_map = cv2.resize(
        landmarks_maps[8],
        (w, h)
    )

    threshold = 0.25 * heart_map.max()

    mask = heart_map > threshold

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return 0

    width = xs.max() - xs.min()

    return width
def calculate_thoracic_width(landmarks_maps, h, w):

    left = cv2.resize(
        landmarks_maps[4],
        (w, h)
    )

    right = cv2.resize(
        landmarks_maps[5],
        (w, h)
    )

    left_mask = left > 0.05 * left.max()

    right_mask = right > 0.05 * right.max()

    ys1, xs1 = np.where(left_mask)

    ys2, xs2 = np.where(right_mask)

    if len(xs1) == 0 or len(xs2) == 0:
        return 0

    thoracic_width = xs2.max() - xs1.min()

    return thoracic_width
def calculate_ctr(
        heart_width,
        thoracic_width):

    if thoracic_width == 0:
        return 0, "Unknown"

    ctr = heart_width / thoracic_width

    if ctr < 0.50:
        status = "Normal"

    elif ctr < 0.60:
        status = "Borderline"

    else:
        status = "Cardiomegaly"

    return round(ctr, 3), status

def geometry_decision(angle, rotation_ratio):
    return "rotated" if rotation_ratio > 0.15 else "normal"

# ─────────────────────────────────────────────
# GEOMETRIC WARPING ALIGNMENT PIPELINE
# ─────────────────────────────────────────────
def anatomical_warp_correction(img_cv2, landmarks):

    h,w = img_cv2.shape[:2]

    spine_x = landmarks["spine_x"]

    lx = landmarks["clavicle_left_x"]
    rx = landmarks["clavicle_right_x"]


    left_dist = abs(spine_x-lx)
    right_dist = abs(rx-spine_x)


    target_dist = (left_dist + right_dist)/2


    left_scale = target_dist / left_dist
    right_scale = target_dist / right_dist


    # limit deformation
    left_scale = np.clip(left_scale, 1 - MAX_CORRECTION,
    1 + MAX_CORRECTION)
    right_scale = np.clip(right_scale, 1 - MAX_CORRECTION,
    1 + MAX_CORRECTION)


    print("======== Anatomical Normalization ========")
    print("Left scale :",left_scale)
    print("Right scale:",right_scale)



    map_x,map_y=np.meshgrid(
        np.arange(w),
        np.arange(h)
    )

    map_x=map_x.astype(np.float32)
    map_y=map_y.astype(np.float32)



    for y in range(h):

        for x in range(w):

            if x < spine_x:

                d=spine_x-x

                new_d=d/left_scale

                map_x[y,x]=spine_x-new_d


            else:

                d=x-spine_x

                new_d=d/right_scale

                map_x[y,x]=spine_x+new_d



    map_x=np.clip(map_x,0,w-1)


    corrected=cv2.remap(
        img_cv2,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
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
            return JSONResponse({"valid": False, "message": "Please upload a valid chest X-ray image."})
        
        cnn_class, cnn_conf, normal_conf, rotated_conf = predict_image(img_pil)
        
        model_left_cm, model_right_cm = predict_clavicle_distances(img_pil)
        left_cm = model_left_cm
        right_cm = model_right_cm

        delta_cm = abs(left_cm - right_cm)

        model_rotation_ratio = delta_cm / max(left_cm, right_cm)
        print(
            f"\n[Regression Model] "
            f"Left: {model_left_cm} cm | "
            f"Right: {model_right_cm} cm"
        )
        
        img_cv2 = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        landmarks = detect_landmarks_xrv(img_cv2)
        
        h, w = img_cv2.shape[:2]
        if landmarks is None:
            landmarks = {
                "spine_x": w // 2, "spine_top_y": int(h * 0.1), "spine_bottom_y": int(h * 0.85),
                "clavicle_left_x": int(w * 0.28), "clavicle_left_y": int(h * 0.22),
                "clavicle_right_x": int(w * 0.72), "clavicle_right_y": int(h * 0.22),
                "image_w": w, "image_h": h,
            }
        
        debug_img = visualize_landmarks(img_cv2, landmarks)
        draw_clavicle_measurements(
            img_cv2,
            landmarks,
            os.path.join(OUTPUT_DIR, "before_correction.jpg")
        )
        cv2.imwrite(os.path.join(OUTPUT_DIR, "debug_landmarks.jpg"), debug_img)
        
        angle, landmark_left_cm, landmark_right_cm, landmark_rotation_ratio, direction, severity = calculate_correction_angle(landmarks)
        left_cm = model_left_cm
        right_cm = model_right_cm
        # -----------------------------
# Existing Parameters
# -----------------------------
        mediastinal_shift, mediastinal_status = calculate_mediastinal_shift(landmarks)

        scapular_status = calculate_scapular_position(landmarks)

        spine_deviation, spine_status = calculate_spine_alignment(landmarks)

# -----------------------------
# New Clinical Parameters
# -----------------------------
        heart_shift, heart_status = calculate_heart_shift(
    landmarks
)

        trachea_deviation, trachea_status = calculate_trachea_deviation(
    landmarks
)

        lung_symmetry, lung_symmetry_status = calculate_lung_symmetry(
    landmarks
)

        clavicle_symmetry = calculate_clavicle_symmetry(
    left_cm,
    right_cm
)

        position_score, position_grade = calculate_position_score(
            clavicle_symmetry,
            mediastinal_shift,
            spine_deviation,
            lung_symmetry,
            landmarks.get("lung_coverage", 0)
        )
        if delta_cm <= 0.15:
            final_status = "NORMAL"

        elif delta_cm <= 0.30:
            final_status = "MILD ROTATION"

        else:
            final_status = "ROTATED"
        rotation_confidence = min((delta_cm / 0.30) * 100, 100)

        
        print("================================\n")
        geo_class = geometry_decision(angle, landmark_rotation_ratio)
        corrected_b64 = None
        post_left_cm, post_right_cm = left_cm, right_cm 
        best_score = position_score
        improvement_percent = 0
        after_symmetry = clavicle_symmetry
        if (
    final_status == "ROTATED"
    and position_score < 95
    and clavicle_symmetry < 95
):
            current_img = img_cv2.copy()
            current_left = left_cm
            current_right = right_cm
            best_img = current_img.copy()

            best_score = position_score

            post_left_cm = left_cm
            post_right_cm = right_cm

            MAX_ITERATIONS = 5
            
            current_left = left_cm
            current_right = right_cm
            for iteration in range(MAX_ITERATIONS):

                print(f"\n========== ITERATION {iteration+1} ==========")

                lm = detect_landmarks_xrv(
                    current_img,
                    is_corrected=True
                )

                if lm is None:
                    break

                current_img = anatomical_warp_correction(
                    current_img,
                    lm
                )

                corrected_pil = Image.fromarray(
                    cv2.cvtColor(current_img, cv2.COLOR_BGR2RGB)
                )

                current_left, current_right = predict_clavicle_distances(corrected_pil)
                # Detect landmarks on the corrected image
                lm = detect_landmarks_xrv(
                    current_img,
                    is_corrected=True
                )

                if lm is None:
                    break
                difference = abs(current_left - current_right)

                # Recalculate positioning metrics for the corrected image
                mediastinal_shift_new, _ = calculate_mediastinal_shift(lm)
                spine_deviation_new, _ = calculate_spine_alignment(lm)
                lung_symmetry_new, _ = calculate_lung_symmetry(lm)

                clavicle_symmetry_new = calculate_clavicle_symmetry(
                    current_left,
                    current_right
                )

                current_score, _ = calculate_position_score(
                    clavicle_symmetry_new,
                    mediastinal_shift_new,
                    spine_deviation_new,
                    lung_symmetry_new,
                    lm.get("lung_coverage", 0)
                )
                print(f"Current Clavicle Symmetry : {clavicle_symmetry_new:.1f}%")
                print(f"Current Lung Symmetry     : {lung_symmetry_new:.1f}%")
                print(f"Current Mediastinal Shift : {mediastinal_shift_new}px")
                print(f"Current Spine Deviation   : {spine_deviation_new}px")
                print(f"Current Position Score    : {current_score}/100")

                print(f"Difference = {difference:.2f} cm")
                print(f"Position Score = {current_score}")

                before_difference = abs(left_cm - right_cm)
                after_difference = abs(current_left - current_right)

                improved = (
    after_difference < before_difference
    and clavicle_symmetry_new >= clavicle_symmetry
    and current_score >= position_score
)
                previous_best = best_score
                if improved:

                    best_score = current_score

                    best_img = current_img.copy()

                    best_landmarks = lm.copy()

                    post_left_cm = current_left

                    post_right_cm = current_right

                    print("✅ Accepted correction")

                else:

                    print("❌ Correction rejected")
                    continue;

                score_improvement=best_score-previous_best

                # Stop if overall positioning is already excellent
                if (
    current_score >=95
    and abs(current_left-current_right) <=0.10
):
                    break

# Stop if score is no longer improving
                if score_improvement < 0.5:
                    print("Position score converged.")
                    break

            corrected_cv2 = best_img   
            final_landmarks = detect_landmarks_xrv(
                corrected_cv2,
                is_corrected=True
            )
            post_left_cm = round(post_left_cm, 2)
            post_right_cm = round(post_right_cm, 2)  
            before_diff = abs(left_cm - right_cm)
            after_diff = abs(post_left_cm - post_right_cm)
            before_symmetry = calculate_clavicle_symmetry(
                left_cm,
                right_cm
            )

            after_symmetry = calculate_clavicle_symmetry(
    post_left_cm,
    post_right_cm
)
            print(f"Difference Before : {before_diff:.2f} cm")
            print(f"Difference After  : {after_diff:.2f} cm")

            if after_diff < before_diff:
                print("✅ Correction improved symmetry")
            else:
                print("⚠️ No improvement")
            # ────────────────────────────────────────────────────────
            # 🖥️ TERMINAL METRICS DASHBOARD (BEFORE VS AFTER)
            # ────────────────────────────────────────────────────────
            # ==========================================================
#           CHEST X-RAY POSITIONING PARAMETERS
# ==========================================================

            print("\n" + "="*72)
            print("              CHEST X-RAY POSITIONING PARAMETERS")
            print("="*72)

            print(f"{'Image':35}: {file.filename}")
            print(f"{'Final Prediction':35}: {final_status}")
            print(f"{'Rotation Direction':35}: {direction}")
            print(f"{'Rotation Severity':35}: {severity}")
            print(f"{'Estimated Rotation Angle':35}: {angle:.2f}°")
            print(f"{'Rotation Ratio':35}: {model_rotation_ratio:.3f}")

            print("-"*72)
            print("OBJECTIVE 2 : ANATOMICAL POSITIONING PARAMETERS")
            print("-"*72)

            print(f"{'Left Clavicle Distance':35}: {left_cm:.2f} cm")
            print(f"{'Right Clavicle Distance':35}: {right_cm:.2f} cm")
            print(f"{'Clavicle Asymmetry':35}: {abs(left_cm-right_cm):.2f} cm")

            print(f"{'Mediastinal Shift':35}: {mediastinal_shift} px")
            print(f"{'Mediastinal Status':35}: {mediastinal_status}")

            print(f"{'Scapular Position':35}: {scapular_status}")
            print(f"{'Heart Shift':35}: {heart_shift} px")
            print(f"{'Heart Status':35}: {heart_status}")

            print(f"{'Trachea Deviation':35}: {trachea_deviation} px")
            print(f"{'Trachea Status':35}: {trachea_status}")

            print(f"{'Lung Symmetry':35}: {lung_symmetry:.1f}%")
            print(f"{'Lung Symmetry Status':35}: {lung_symmetry_status}")

            print(f"{'Clavicle Symmetry':35}: {clavicle_symmetry:.1f}%")

            print(f"{'Position Quality Score':35}: {position_score}/100")
            print(f"{'Position Grade':35}: {position_grade}")
            print(f"{'Lung Coverage':35}: {landmarks.get('lung_coverage',0)} %")

            print("-"*72)
            print("AFTER CORRECTION")
            print("-"*72)

            print(f"{'Left Clavicle Distance':35}: {post_left_cm:.2f} cm")
            print(f"{'Right Clavicle Distance':35}: {post_right_cm:.2f} cm")
            print(f"{'Residual Asymmetry':35}: {abs(post_left_cm-post_right_cm):.2f} cm")

            improvement = before_diff - after_diff
            improvement_percent = (improvement / before_diff) * 100 if before_diff > 0 else 0
            print(f"{'Improvement':35}: {improvement:.2f} cm")
            print(f"{'Improvement (%)':35}: {improvement_percent:.1f}%")
            if improvement > 0:
                print(f"{'Correction Status':35}: SUCCESS")
            else:
                print(f"{'Correction Status':35}: NO IMPROVEMENT")

            print("="*72 + "\n")
            
            # ────────────────────────────────────────────────────────

            corrected_b64 = image_to_base64(corrected_cv2)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"corrected_{file.filename}"), corrected_cv2)
        else:
            print("\n" + "═"*50)
            print(" ✅ ALIGNMENT WITHIN NORMAL MARGINS — SKIPPING WARP")
            print(f"  Left Clavicle: {left_cm} cm  |  Right Clavicle: {right_cm} cm")
            print("═"*50 + "\n")
            
        return JSONResponse({
            "valid": True,
            "final_prediction": final_status,
            "geometry_prediction": geo_class,
            "normal_conf": round(normal_conf, 1),
            "rotated_conf": round(rotated_conf, 1),
            "mediastinal_shift": mediastinal_shift,
            "mediastinal_status": mediastinal_status,
            "scapular_status": scapular_status,
            "spine_alignment": spine_status,
            "spine_deviation": spine_deviation,

            "status": final_status,
            "direction": direction,
            "severity": severity,
            "angle": angle,
            "rotation_ratio": model_rotation_ratio,
            "landmark_rotation_ratio": landmark_rotation_ratio,
            "left_cm": left_cm,
            "right_cm": right_cm,
            "post_corrected_left_cm": post_left_cm,
            "post_corrected_right_cm": post_right_cm,
            "heart_shift": heart_shift,
            "heart_status": heart_status,

            "trachea_deviation": trachea_deviation,
            "trachea_status": trachea_status,

            "lung_symmetry": lung_symmetry,
            "lung_symmetry_status": lung_symmetry_status,

            "clavicle_symmetry": clavicle_symmetry,
            "post_clavicle_symmetry": after_symmetry,
            "improvement_percent": improvement_percent,
            "post_position_score": best_score,
            "position_score": position_score,
            "position_grade": position_grade,
            "original_img": image_to_base64(img_cv2),
            "corrected_img": corrected_b64 if corrected_b64 else image_to_base64(img_cv2),
        })
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        return JSONResponse({"valid": False, "message": f"Error: {str(e)}"})

@app.get("/")
def root():
    return {"message": "✅ Chest X-Ray Analysis API is running!"}
