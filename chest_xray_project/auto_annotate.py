import cv2
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from skimage.filters import frangi

# ==========================================================
# SETTINGS
# ==========================================================

IMAGE_FOLDER = r"E:\normal_dataset\Normal images"
OUTPUT_EXCEL = r"E:\normal_dataset\auto_annotations.xlsx"

DEBUG_FOLDER = r"E:\normal_dataset\debug"

os.makedirs(DEBUG_FOLDER, exist_ok=True)

PIXEL_SPACING_MM = 0.912      # Chest X-ray pixel spacing

SEARCH_HEIGHT = 0.32          # search only upper 32%
SEARCH_WIDTH = 180            # pixels around spine

CLAHE = cv2.createCLAHE(
    clipLimit=3.0,
    tileGridSize=(8,8)
)

def detect_spine_column(gray):

    h, w = gray.shape

    # Enhance contrast
    enhanced = CLAHE.apply(gray)

    # Only central strip
    cx = w // 2
    strip_width = int(w * 0.25)

    strip = enhanced[:, cx-strip_width:cx+strip_width]

    # Blur
    strip = cv2.GaussianBlur(strip, (5,5), 0)

    # Sobel vertical response
    sobel = cv2.Sobel(
        strip,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    energy = np.sum(np.abs(sobel), axis=0)

    spine_local = np.argmax(energy)

    spine_x = cx - strip_width + spine_local

    return int(spine_x)

def preprocess_upper_chest(gray):

    h, w = gray.shape

    upper = gray[:int(h * SEARCH_HEIGHT), :]

    upper = CLAHE.apply(upper)

    upper = cv2.GaussianBlur(upper, (5,5), 0)

    edges = cv2.Canny(
        upper,
        threshold1=40,
        threshold2=120
    )

    kernel = np.ones((3,3), np.uint8)

    edges = cv2.dilate(edges, kernel, iterations=1)

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    return edges

def find_medial_edge(edges, spine_x, side):

    h, w = edges.shape

    if side == "left":

        roi = edges[:, max(0, spine_x-SEARCH_WIDTH):spine_x]

        ys, xs = np.where(roi > 0)

        if len(xs) == 0:
            return None

        score = xs + ys*0.25

        idx = np.argmax(score)

        x = xs[idx] + max(0, spine_x-SEARCH_WIDTH)
        y = ys[idx]

        return int(x), int(y)

    else:

        roi = edges[:, spine_x:min(w, spine_x+SEARCH_WIDTH)]

        ys, xs = np.where(roi > 0)

        if len(xs) == 0:
            return None

        score = -xs + ys*0.25

        idx = np.argmax(score)

        x = xs[idx] + spine_x
        y = ys[idx]

        return int(x), int(y)
    
def detect_clavicles(gray, spine_x):

    h, w = gray.shape

    # ---------------------------------------
    # Search only clavicle region
    # ---------------------------------------
    y1 = int(h * 0.08)
    y2 = int(h * 0.28)

    roi = gray[y1:y2, :]

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    roi = clahe.apply(roi)

    # Bone enhancement
    vessel = frangi(roi.astype(np.float32)/255)

    vessel = (255*vessel/vessel.max()).astype(np.uint8)

    vessel = cv2.GaussianBlur(vessel,(3,3),0)

    _,th = cv2.threshold(
        vessel,
        40,
        255,
        cv2.THRESH_BINARY
    )

    kernel=np.ones((3,3),np.uint8)

    th=cv2.morphologyEx(
        th,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    contours,_=cv2.findContours(
        th,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    left=None
    right=None

    bestL=-99999
    bestR=-99999

    expected_y=h*0.18

    for cnt in contours:

        area=cv2.contourArea(cnt)

        if area<80:
            continue

        pts=cnt.reshape(-1,2)

        pts[:,1]+=y1

        cx=np.mean(pts[:,0])

        if cx<spine_x:

            medial=pts[np.argmax(pts[:,0])]

            mx,my=medial

            score=(
                area
                -abs(mx-spine_x)*3
                -abs(my-expected_y)*2
            )

            if score>bestL:

                bestL=score
                left=(mx,my)

        else:

            medial=pts[np.argmin(pts[:,0])]

            mx,my=medial

            score=(
                area
                -abs(mx-spine_x)*3
                -abs(my-expected_y)*2
            )

            if score>bestR:

                bestR=score
                right=(mx,my)

    if left is None or right is None:
        return None,None,None,None

    lx,ly=left
    rx,ry=right

    return int(lx),int(ly),int(rx),int(ry)

def process_image(image_path):

    img = cv2.imread(image_path)

    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape

    # -----------------------------
    # Spine detection
    # -----------------------------
    spine_x = detect_spine_column(gray)

    # -----------------------------
    # Better clavicle detection
    # -----------------------------
    lx, ly, rx, ry = detect_clavicles(gray, spine_x)

    if lx is None:
        return None

    # -----------------------------
    # Pixel distances
    # -----------------------------
    left_px = abs(spine_x - lx)
    right_px = abs(rx - spine_x)

    # -----------------------------
    # Convert using pixel spacing
    # -----------------------------
    PIXEL_SPACING_MM = 0.139

    left_cm = round(left_px * PIXEL_SPACING_MM / 10, 2)
    right_cm = round(right_px * PIXEL_SPACING_MM / 10, 2)

    asymmetry = round(abs(left_cm - right_cm), 2)

    if asymmetry < 0.5:
        label = "Normal"
    else:
        label = "Rotated"

    # -----------------------------
    # Debug Image
    # -----------------------------
    debug = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    cv2.line(
        debug,
        (spine_x, 0),
        (spine_x, h),
        (0,255,0),
        2
    )

    cv2.circle(debug,(lx,ly),8,(255,0,0),-1)
    cv2.circle(debug,(rx,ry),8,(0,0,255),-1)

    cv2.line(debug,(lx,ly),(spine_x,ly),(255,0,0),2)
    cv2.line(debug,(spine_x,ry),(rx,ry),(0,0,255),2)

    cv2.putText(
        debug,
        f"{left_cm:.2f} cm",
        (lx-90,ly-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,0,0),
        2
    )

    cv2.putText(
        debug,
        f"{right_cm:.2f} cm",
        (spine_x+20,ry-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,0,255),
        2
    )

    os.makedirs("debug_images", exist_ok=True)

    cv2.imwrite(
        os.path.join(
            "debug_images",
            os.path.basename(image_path)
        ),
        debug
    )

    return {

        "spine_x": spine_x,

        "spine_top_y": int(h*0.1),

        "spine_bottom_y": int(h*0.9),

        "clavicle_left_x": lx,
        "clavicle_left_y": ly,

        "clavicle_right_x": rx,
        "clavicle_right_y": ry,

        "left_dist_px": left_px,
        "right_dist_px": right_px,

        "left_cm": left_cm,
        "right_cm": right_cm,

        "asymmetry_cm": asymmetry,

        "label": label,

        "image_width": w,
        "image_height": h
    }

