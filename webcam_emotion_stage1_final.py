import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

import sys
import cv2
import time
import subprocess
import csv
import json
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
import matplotlib.pyplot as plt
from temporal_logic import ema_update, stabilizer_step

# ---------------- CLI ----------------
MODE = "webcam"
INPUT_PATH = None

if len(sys.argv) >= 2:
    MODE = sys.argv[1].lower().strip()
if len(sys.argv) >= 3:
    INPUT_PATH = sys.argv[2]

if MODE not in ["webcam", "image", "video"]:
    print("Usage:")
    print("  python emotion_multi.py webcam")
    print("  python emotion_multi.py image /path/to/photo.jpg")
    print("  python emotion_multi.py video /path/to/video.mp4")
    sys.exit(1)

if MODE in ["image", "video"] and not INPUT_PATH:
    print(f"ERROR: MODE={MODE} نیاز به مسیر فایل دارد.")
    sys.exit(1)

# ---------------- تنظیمات ----------------
MODEL_ID = "mo-thecreator/vit-Facial-Expression-Recognition"

# Face DNN files
DNN_PROTO = "face_dnn/deploy.prototxt"
DNN_MODEL = "face_dnn/res10_300x300_ssd_iter_140000.caffemodel"
FACE_CONF_THRESH = 0.60

# Crop
CROP_MARGIN = 0.25

# Speed control (برای webcam/video)
PRED_EVERY_SEC = 0.35
PRED_MIN = 0.10
PRED_MAX = 2.50
PRED_STEP = 0.05

# EMA smoothing
EMA_ALPHA = 0.65

# Tracking / anti-jitter
IOU_THRESH = 0.12
TRACK_TTL_SEC = 1.2

# Fix 1: ID Lock
ID_LOCK_SEC = 0.8
id_lock_until = defaultdict(lambda: 0.0)

# Fix 2: Stable emotion switching
STABLE_EMO_COUNT = 3
stable_label = defaultdict(lambda: None)
pending_label = defaultdict(lambda: None)
stable_count = defaultdict(int)

# Alert (برای webcam/video)
ALERT_ENABLED = True
ANGRY_ALERT_SEC = 2.5
ANGRY_GATE_MIN_CONF = 0.32

# Calibration (حل angry vs disgust)
ANGRY_BIAS = 1.45
DISGUST_PENALTY = 0.82

# Features
BEEP_ON_ALERT = True
FREEZE_ON_ALERT = True
FREEZE_SEC = 1.5
SAVE_SCREENSHOT_ON_ALERT = True
ALERT_OUTPUT_DIR = "alert_outputs"

# Timeline
TIMELINE_ENABLED = True

# ---------------- Stage 1: Evaluation logging ----------------
# این مرحله فقط خروجی‌ها را ثبت می‌کند و منطق اصلی پروژه را تغییر نمی‌دهد.
EVAL_OUTPUT_ROOT = "evaluation_outputs"
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
INITIAL_PRED_EVERY_SEC = PRED_EVERY_SEC
SOURCE_NAME = (
    os.path.splitext(os.path.basename(INPUT_PATH))[0]
    if INPUT_PATH else "webcam"
)
RUN_DIR = os.path.join(EVAL_OUTPUT_ROOT, f"{MODE}_{SOURCE_NAME}_{RUN_TIMESTAMP}")
os.makedirs(RUN_DIR, exist_ok=True)

PREDICTIONS_CSV = os.path.join(RUN_DIR, "emotion_predictions.csv")
RAW_TIMELINE_CSV = os.path.join(RUN_DIR, "raw_timeline.csv")
STABILIZED_TIMELINE_CSV = os.path.join(RUN_DIR, "stabilized_timeline.csv")
METADATA_JSON = os.path.join(RUN_DIR, "run_metadata.json")

# هر ردیف: یک face ID در یک فریم.
prediction_rows = []
frame_counter = 0
source_frame_counter = 0
source_fps = None

# probability خام مدل را جدا نگه می‌داریم تا در مراحل بعدی baseline واقعی ViT
# را بدون EMA بتوانیم از خروجی EMA و stabilized جدا کنیم.
raw_probs = {}
last_inference_updated = defaultdict(lambda: False)

# ---- برای حالت image: EMA و Alert و Freeze را منطقی خاموش/ساده می‌کنیم ----
if MODE == "image":
    # برای یک فریم، EMA معنی ندارد؛ بهترین: یک inference دقیق
    EMA_ALPHA = 1.0
    PRED_EVERY_SEC = 0.0
    ALERT_ENABLED = False
    FREEZE_ON_ALERT = False
    TIMELINE_ENABLED = False

# Text icons
EMO_ICON = {
    "happy": ":)",
    "neutral": ":|",
    "surprise": "?!",
    "sad": ":(",
    "angry": "!!!",
    "fear": "!!",
    "disgust": "x_x",
    "…": "?"
}

# Colors
EMO_COLOR = {
    "happy": (0, 255, 0),
    "neutral": (255, 255, 0),
    "surprise": (0, 255, 255),
    "sad": (255, 0, 0),
    "angry": (0, 0, 255),
    "fear": (255, 0, 255),
    "disgust": (0, 128, 255),
}

EMO_TO_ID = {"neutral": 0, "happy": 1, "surprise": 2, "sad": 3, "angry": 4, "fear": 5, "disgust": 6, "…": -1}
ID_TO_EMO = {v: k for k, v in EMO_TO_ID.items()}

# ---------------- Label normalization ----------------
def norm_label(lab: str) -> str:
    lab = (lab or "").lower().strip()
    if "ang" in lab:
        return "angry"
    if "disg" in lab:
        return "disgust"
    if "happ" in lab:
        return "happy"
    if "neut" in lab:
        return "neutral"
    if "sad" in lab:
        return "sad"
    if "surp" in lab:
        return "surprise"
    if "fear" in lab:
        return "fear"
    return lab

def is_angry(label: str) -> bool:
    return norm_label(label) == "angry"


def label_and_score(probs, apply_calibration=True, apply_gate=True):
    """Return label, score and top-3 from a probability vector."""
    if probs is None or probs.sum() <= 0:
        return "…", 0.0, []

    p = probs.copy()

    if apply_calibration:
        for i in angry_idxs:
            p[i] *= ANGRY_BIAS
        for i in disgust_idxs:
            p[i] *= DISGUST_PENALTY

    idxs = np.argsort(-p)[:3]
    topk = [(norm_label(id2label[int(i)]), float(p[int(i)])) for i in idxs]
    dom_label, dom_score = topk[0]

    if apply_gate and is_angry(dom_label) and dom_score < ANGRY_GATE_MIN_CONF:
        dom_label = "neutral"

    return dom_label, dom_score, topk


def score_for_label(probs, label):
    """Return the calibrated score of a specific emotion label."""
    if probs is None or probs.sum() <= 0 or label in (None, "…"):
        return 0.0

    p = probs.copy()
    for i in angry_idxs:
        p[i] *= ANGRY_BIAS
    for i in disgust_idxs:
        p[i] *= DISGUST_PENALTY

    for i in range(num_labels):
        if norm_label(id2label[i]) == label:
            return float(p[i])
    return 0.0


def log_prediction(frame_idx, source_time_sec, runtime_elapsed_sec, fid, bbox, num_faces,
                   inference_updated, model_label, model_score,
                   raw_label, raw_score, ema_label, ema_score,
                   stabilized_label, stabilized_score):
    """Store all prediction stages for later evaluation."""
    x, y, w, h = bbox
    prediction_rows.append({
        "frame_index": int(frame_idx),
        "source_time_sec": float(source_time_sec),
        "runtime_elapsed_sec": float(runtime_elapsed_sec),
        "face_id": int(fid),
        "num_faces": int(num_faces),
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h),
        "inference_updated": int(bool(inference_updated)),
        "model_label": model_label,
        "model_score": float(model_score),
        "raw_label": raw_label,
        "raw_score": float(raw_score),
        "ema_label": ema_label,
        "ema_score": float(ema_score),
        "stabilized_label": stabilized_label,
        "stabilized_score": float(stabilized_score),
    })


def save_stage1_outputs():
    """Save stage-1 CSV/JSON outputs."""
    fieldnames = [
        "frame_index", "source_time_sec", "runtime_elapsed_sec", "face_id", "num_faces",
        "x", "y", "w", "h", "inference_updated",
        "model_label", "model_score",
        "raw_label", "raw_score",
        "ema_label", "ema_score",
        "stabilized_label", "stabilized_score",
    ]

    with open(PREDICTIONS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(prediction_rows)

    with open(RAW_TIMELINE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "source_time_sec", "runtime_elapsed_sec", "face_id", "raw_label", "raw_score"])
        for row in prediction_rows:
            if row["raw_label"] != "…":
                writer.writerow([
                    row["frame_index"], row["source_time_sec"], row["runtime_elapsed_sec"], row["face_id"],
                    row["raw_label"], row["raw_score"]
                ])

    with open(STABILIZED_TIMELINE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_index", "source_time_sec", "runtime_elapsed_sec", "face_id",
            "stabilized_label", "stabilized_score"
        ])
        for row in prediction_rows:
            if row["stabilized_label"] != "…":
                writer.writerow([
                    row["frame_index"], row["source_time_sec"], row["runtime_elapsed_sec"], row["face_id"],
                    row["stabilized_label"], row["stabilized_score"]
                ])

    metadata = {
        "stage": 1,
        "created_at": RUN_TIMESTAMP,
        "mode": MODE,
        "input_path": INPUT_PATH,
        "model_id": MODEL_ID,
        "face_conf_threshold": FACE_CONF_THRESH,
        "crop_margin": CROP_MARGIN,
        "pred_every_sec_initial": INITIAL_PRED_EVERY_SEC,
        "pred_every_sec_final": PRED_EVERY_SEC,
        "ema_alpha": EMA_ALPHA,
        "iou_threshold": IOU_THRESH,
        "track_ttl_sec": TRACK_TTL_SEC,
        "id_lock_sec": ID_LOCK_SEC,
        "stable_emo_count": STABLE_EMO_COUNT,
        "angry_bias": ANGRY_BIAS,
        "disgust_penalty": DISGUST_PENALTY,
        "angry_gate_min_conf": ANGRY_GATE_MIN_CONF,
        "clahe_clip_limit": 2.0,
        "clahe_tile_grid_size": [8, 8],
        "rows_saved": len(prediction_rows),
        "frames_processed": frame_counter,
        "source_fps": source_fps,
        "source_frame_count": source_frame_counter,
        "definitions": {
            "model_label": "Direct argmax from model softmax probabilities, before calibration and angry gate.",
            "raw_label": "Model output after existing calibration/angry gate, before EMA and stable switching.",
            "ema_label": "Output from EMA-smoothed probabilities after existing calibration/angry gate, before stable switching.",
            "stabilized_label": "Final output after the stable-emotion switching logic; the candidate counter advances only on fresh inference updates.",
            "stabilization_observation_unit": "STABLE_EMO_COUNT counts consecutive new model-inference events, not repeated video-frame rows. The first valid label initializes the stable output immediately.",
            "ema_initialization": "The first inference initializes EMA directly from its probability vector; subsequent inferences use alpha * current + (1-alpha) * previous EMA.",
            "inference_updated": "1 means a new model inference was performed for this face on this frame; 0 means the last available prediction is carried forward and is not a new observation for stabilization.",
            "source_time_sec": "For video mode, derived from the source frame index and source FPS; for webcam mode, elapsed capture time.",
            "runtime_elapsed_sec": "Wall-clock elapsed time spent processing the run; not suitable as the video ground-truth time axis.",
        },
        "output_files": {
            "predictions_csv": PREDICTIONS_CSV,
            "raw_timeline_csv": RAW_TIMELINE_CSV,
            "stabilized_timeline_csv": STABILIZED_TIMELINE_CSV,
            "metadata_json": METADATA_JSON,
        },
    }
    with open(METADATA_JSON, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\nStage 1 outputs saved in:", RUN_DIR)
    print("-", PREDICTIONS_CSV)
    print("-", RAW_TIMELINE_CSV)
    print("-", STABILIZED_TIMELINE_CSV)
    print("-", METADATA_JSON)

def beep():
    if not BEEP_ON_ALERT:
        return
    try:
        subprocess.Popen(
            ["afplay", "/System/Library/Sounds/Ping.aiff"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    except Exception:
        print("\a", end="")

def crop_with_margin(frame, x, y, w, h, margin=CROP_MARGIN):
    H, W = frame.shape[:2]
    mx = int(w * margin)
    my = int(h * margin)
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(W, x + w + mx)
    y2 = min(H, y + h + my)
    return frame[y1:y2, x1:x2]

def apply_clahe_bgr(face_bgr):
    ycrcb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y = clahe.apply(y)
    out = cv2.merge([y, cr, cb])
    return cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)

def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx); y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw); y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0

def stabilize_emotion(fid, dom_label, inference_updated=False):
    """Update per-face stabilization state only on a fresh model inference.

    Recorded frame rows between inference updates carry forward the current
    stabilized label; they do not count as new observations.
    """
    new_stable, new_pending, new_count = stabilizer_step(
        stable_label[fid],
        pending_label[fid],
        stable_count[fid],
        dom_label,
        STABLE_EMO_COUNT,
        bool(inference_updated),
    )
    stable_label[fid] = new_stable
    pending_label[fid] = new_pending
    stable_count[fid] = new_count
    return new_stable if new_stable is not None else "…"

def save_alert_screenshots(frame_bgr, face_bgr, fid, dom_label, dom_score):
    if not SAVE_SCREENSHOT_ON_ALERT:
        return
    os.makedirs(ALERT_OUTPUT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{ALERT_OUTPUT_DIR}/alert_fid{fid}_{dom_label}_{dom_score:.2f}_{ts}"
    cv2.imwrite(base + "_FULL.png", frame_bgr)
    cv2.imwrite(base + "_FACE.png", face_bgr)

def plot_timeline(timeline_data, suffix="stabilized"):
    if not timeline_data:
        print(f"No {suffix} timeline collected.")
        return
    for fid, rows in timeline_data.items():
        ts = [r[0] for r in rows]
        ys = [EMO_TO_ID.get(r[1], -1) for r in rows]
        if len(ts) < 2:
            continue

        plt.figure()
        plt.plot(ts, ys, marker="o")
        uniq = sorted(set(ys))
        plt.yticks(uniq, [ID_TO_EMO.get(v, str(v)) for v in uniq])
        plt.xlabel("Time (sec)")
        plt.ylabel("Dominant emotion")
        plt.title(f"{suffix.title()} Emotion Timeline - Face ID {fid}")
        plt.grid(True)

        out_name = os.path.join(RUN_DIR, f"timeline_{suffix}_face_{fid}.png")
        plt.savefig(out_name, dpi=160, bbox_inches="tight")
        print("Saved:", out_name)
        plt.close()

def draw_hud(frame, fps):
    y = 25
    cv2.putText(frame, f"MODE: {MODE}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    y += 25
    if MODE != "image":
        cv2.putText(frame, f"FPS: {fps:.1f} | Infer: {PRED_EVERY_SEC:.2f}s (+/-)",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += 22
        cv2.putText(frame, f"Calib: angry*x{ANGRY_BIAS:.2f}, disgust*x{DISGUST_PENALTY:.2f}",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        y += 22
        cv2.putText(frame, f"Alert: {'ON' if ALERT_ENABLED else 'OFF'} (a) | Timeline: {'ON' if TIMELINE_ENABLED else 'OFF'} (t)",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        y += 22
        cv2.putText(frame, "Keys: q quit | r reset | +/- speed", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    else:
        cv2.putText(frame, "Image mode: press any key to exit", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

# ---------------- Face DNN ----------------
net = cv2.dnn.readNetFromCaffe(DNN_PROTO, DNN_MODEL)

def detect_faces_dnn(frame_bgr):
    h, w = frame_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(frame_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    boxes = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < FACE_CONF_THRESH:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w - 1, x2); y2 = min(h - 1, y2)
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        boxes.append((x1, y1, bw, bh))
    return boxes

# ---------------- Emotion model (Batch) ----------------
device = torch.device("cpu")
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID).to(device)
model.eval()

id2label = model.config.id2label
num_labels = model.config.num_labels
angry_idxs = [i for i in range(num_labels) if norm_label(id2label[i]) == "angry"]
disgust_idxs = [i for i in range(num_labels) if norm_label(id2label[i]) == "disgust"]

# ---------------- Runtime state ----------------
# Tracking IDs
prev_tracks = []
next_face_id = 0
last_seen = {}

def match_faces(curr_faces, prev_tracks, thresh=IOU_THRESH):
    global next_face_id
    used_prev = set()
    curr_tracks = []
    for c in curr_faces:
        best_i, best_j = 0.0, -1
        for j, (p_bbox, p_fid) in enumerate(prev_tracks):
            if j in used_prev:
                continue
            v = iou(c, p_bbox)
            if v > best_i:
                best_i, best_j = v, j
        if best_i > thresh and best_j != -1:
            used_prev.add(best_j)
            curr_tracks.append((c, prev_tracks[best_j][1]))
        else:
            curr_tracks.append((c, next_face_id))
            next_face_id += 1
    return curr_tracks

ema_probs = {}  # fid -> np.array(num_labels,)
last_pred_time = defaultdict(lambda: 0.0)

angry_start = defaultdict(lambda: None)
alert_active = defaultdict(lambda: False)
prev_alert_active = defaultdict(lambda: False)

timeline = defaultdict(list)
raw_timeline = defaultdict(list)

freeze_until = 0.0
freeze_frame = None

# FPS
fps = 0.0
t_prev = time.time()
t0 = time.time()

def reset_all_state():
    global prev_tracks, frame_counter, source_frame_counter, t0, t_prev, fps
    prev_tracks = []
    last_seen.clear()
    ema_probs.clear()
    raw_probs.clear()
    last_inference_updated.clear()
    last_pred_time.clear()
    angry_start.clear()
    alert_active.clear()
    prev_alert_active.clear()
    timeline.clear()
    raw_timeline.clear()
    prediction_rows.clear()
    frame_counter = 0
    source_frame_counter = 0
    t0 = time.time()
    t_prev = t0
    fps = 0.0
    id_lock_until.clear()
    stable_label.clear()
    pending_label.clear()
    stable_count.clear()

def process_frame(frame):
    """پردازش یک فریم: تشخیص صورت‌ها، batch inference، رسم خروجی روی همان frame"""
    global freeze_until, freeze_frame, fps, t_prev, frame_counter, source_frame_counter

    frame_counter += 1
    if MODE == "video":
        source_frame_counter += 1
    now = time.time()

    # FPS فقط برای webcam/video
    if MODE != "image":
        dt = now - t_prev
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
        t_prev = now

    # Detect faces
    faces = detect_faces_dnn(frame)

    # Track IDs
    curr_tracks = match_faces(faces, prev_tracks)
    prev_tracks[:] = curr_tracks

    for _, fid in curr_tracks:
        last_seen[fid] = now

    # TTL cleanup
    if MODE != "image":
        stale = [fid for fid, t in last_seen.items() if now - t > TRACK_TTL_SEC]
        for fid in stale:
            last_seen.pop(fid, None)
            ema_probs.pop(fid, None)
            raw_probs.pop(fid, None)
            last_inference_updated.pop(fid, None)
            last_pred_time.pop(fid, None)
            angry_start.pop(fid, None)
            alert_active.pop(fid, None)
            prev_alert_active.pop(fid, None)
            timeline.pop(fid, None)
            raw_timeline.pop(fid, None)
            id_lock_until.pop(fid, None)
            stable_label.pop(fid, None)
            pending_label.pop(fid, None)
            stable_count.pop(fid, None)

    draw_hud(frame, fps)

    # Prepare batch
    to_infer = []
    infer_fids = []

    for (x, y, w, h), fid in curr_tracks:
        if now >= id_lock_until[fid]:
            id_lock_until[fid] = now + ID_LOCK_SEC

        face_bgr = crop_with_margin(frame, x, y, w, h, margin=CROP_MARGIN)
        face_bgr = apply_clahe_bgr(face_bgr)

        if fid not in ema_probs:
            ema_probs[fid] = np.zeros((num_labels,), dtype=np.float32)
            last_pred_time[fid] = 0.0

        # برای image mode، همیشه infer کن
        due = True if MODE == "image" else ((now - last_pred_time[fid]) >= PRED_EVERY_SEC)
        if due:
            rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            to_infer.append(Image.fromarray(rgb))
            infer_fids.append(fid)

    # Batch inference
    for fid in list(ema_probs.keys()):
        last_inference_updated[fid] = False

    if to_infer:
        with torch.no_grad():
            inputs = processor(images=to_infer, return_tensors="pt").to(device)
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)

        for fid, p in zip(infer_fids, probs):
            # First inference initializes EMA with the real probability vector;
            # zero-initializing then blending would shrink its total mass to alpha.
            previous_ema = None if fid not in raw_probs else ema_probs.get(fid)
            ema_probs[fid] = ema_update(previous_ema, p, EMA_ALPHA)
            raw_probs[fid] = p.copy()
            last_pred_time[fid] = now
            last_inference_updated[fid] = True

    # Draw/logic per face
    for (x, y, w, h), fid in curr_tracks:
        p_raw = raw_probs.get(fid, None)
        p_ema = ema_probs.get(fid, None)

        # 1) direct model output (without calibration)
        model_label, model_score, _ = label_and_score(
            p_raw, apply_calibration=False, apply_gate=False
        )
        # 2) raw baseline: calibration/gate, but before EMA/stable switching
        raw_label, raw_score, _ = label_and_score(p_raw, apply_calibration=True)
        # 3) EMA output before stable switching
        ema_label, ema_score, topk = label_and_score(p_ema, apply_calibration=True)

        if ema_label == "…":
            stabilized_label = "…"
            stabilized_score = 0.0
        else:
            stabilized_label = ema_label
            if MODE != "image":
                stabilized_label = stabilize_emotion(
                    fid, ema_label, inference_updated=last_inference_updated[fid]
                )
            stabilized_score = score_for_label(p_ema, stabilized_label)

        # حفظ رفتار قبلی UI
        dom_label = stabilized_label
        # برای اینکه behavior قبلی UI عوض نشود، score نمایش‌داده‌شده همان score
        # مربوط به خروجی EMA/top-k فعلی باقی می‌ماند.
        dom_score = ema_score

        # Timeline logging: خام و stabilized جدا ذخیره می‌شوند.
        if TIMELINE_ENABLED and MODE != "image":
            if raw_label != "…":
                raw_timeline[fid].append((now - t0, raw_label, raw_score))
            if stabilized_label != "…":
                timeline[fid].append((now - t0, stabilized_label, stabilized_score))

        # ذخیره خروجی برای مراحل بعدی ارزیابی
        log_prediction(
            frame_idx=frame_counter,
            source_time_sec=(source_frame_counter - 1) / source_fps if (MODE == "video" and source_fps) else (now - t0),
            runtime_elapsed_sec=now - t0,
            fid=fid,
            bbox=(x, y, w, h),
            num_faces=len(curr_tracks),
            inference_updated=last_inference_updated[fid],
            model_label=model_label,
            model_score=model_score,
            raw_label=raw_label,
            raw_score=raw_score,
            ema_label=ema_label,
            ema_score=ema_score,
            stabilized_label=stabilized_label,
            stabilized_score=stabilized_score,
        )

        # Alert only for webcam/video
        if MODE != "image":
            if ALERT_ENABLED:
                if is_angry(dom_label):
                    if angry_start[fid] is None:
                        angry_start[fid] = now
                    elif now - angry_start[fid] >= ANGRY_ALERT_SEC:
                        alert_active[fid] = True
                else:
                    angry_start[fid] = None
                    alert_active[fid] = False
            else:
                angry_start[fid] = None
                alert_active[fid] = False

            just_turned_on = (not prev_alert_active[fid]) and alert_active[fid]
            prev_alert_active[fid] = alert_active[fid]
        else:
            just_turned_on = False

        face_bgr_for_save = crop_with_margin(frame, x, y, w, h, margin=CROP_MARGIN)

        if just_turned_on:
            beep()
            save_alert_screenshots(frame, face_bgr_for_save, fid, dom_label, dom_score)
            if FREEZE_ON_ALERT:
                freeze_frame = frame.copy()
                freeze_until = now + FREEZE_SEC

        color = EMO_COLOR.get(dom_label, (0, 255, 0))
        if MODE != "image" and alert_active[fid]:
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        icon = EMO_ICON.get(dom_label, "?")
        label_text = f"ID {fid} | {icon} {dom_label} ({dom_score:.2f})"
        if MODE != "image" and alert_active[fid]:
            label_text += "  !!! ALERT"
        cv2.putText(frame, label_text, (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        for i, (lab, sc) in enumerate(topk):
            icon2 = EMO_ICON.get(lab, "")
            txt = f"{i+1}) {icon2} {lab}: {sc:.2f}"
            cv2.putText(frame, txt, (x, y + h + 20 + 20 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    return frame

# ---------------- Run modes ----------------
if MODE == "image":
    frame = cv2.imread(INPUT_PATH)
    if frame is None:
        raise ValueError("Image not found. مسیر عکس اشتباه است.")
    out = process_frame(frame)
    cv2.imshow("Emotion (IMAGE)", out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    save_stage1_outputs()
    sys.exit(0)

# webcam/video
if MODE == "webcam":
    cap = cv2.VideoCapture(0)
else:
    cap = cv2.VideoCapture(INPUT_PATH)

source_fps = cap.get(cv2.CAP_PROP_FPS) if MODE == "video" else None
if MODE == "video" and (not source_fps or source_fps <= 0):
    raise ValueError("Unable to determine source video FPS.")

print(f"Running MODE={MODE} INPUT={INPUT_PATH}")

while True:
    # Freeze screen (فقط برای webcam/video)
    if FREEZE_ON_ALERT and freeze_frame is not None and time.time() < freeze_until:
        show = freeze_frame.copy()
        cv2.putText(show, "ALERT FREEZE", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        cv2.imshow("Emotion (webcam/video)", show)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("+") or key == ord("="):
            PRED_EVERY_SEC = max(PRED_MIN, PRED_EVERY_SEC - PRED_STEP)
        elif key == ord("-") or key == ord("_"):
            PRED_EVERY_SEC = min(PRED_MAX, PRED_EVERY_SEC + PRED_STEP)
        elif key == ord("t"):
            TIMELINE_ENABLED = not TIMELINE_ENABLED
        elif key == ord("a"):
            ALERT_ENABLED = not ALERT_ENABLED
        elif key == ord("r"):
            reset_all_state()
        continue
    else:
        freeze_frame = None

    ok, frame = cap.read()
    if not ok:
        break

    out = process_frame(frame)
    cv2.imshow("Emotion (webcam/video)", out)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("+") or key == ord("="):
        PRED_EVERY_SEC = max(PRED_MIN, PRED_EVERY_SEC - PRED_STEP)
    elif key == ord("-") or key == ord("_"):
        PRED_EVERY_SEC = min(PRED_MAX, PRED_EVERY_SEC + PRED_STEP)
    elif key == ord("t"):
        TIMELINE_ENABLED = not TIMELINE_ENABLED
    elif key == ord("a"):
        ALERT_ENABLED = not ALERT_ENABLED
    elif key == ord("r"):
        reset_all_state()

cap.release()
cv2.destroyAllWindows()

if TIMELINE_ENABLED and MODE != "image":
    plot_timeline(raw_timeline, suffix="raw")
    plot_timeline(timeline, suffix="stabilized")

save_stage1_outputs()
print("Done.")