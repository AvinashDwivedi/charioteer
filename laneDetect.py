"""
road_and_obstacle_decision.py

Detect + decide (YOLOv8 + OpenCV heuristics), tuned for mixed / Indian-style roads.
Uses GPU automatically if available for YOLOv8 inference.
"""

import os
import cv2
import numpy as np
import time
import torch                          # ADDED: torch for CUDA checks
from ultralytics import YOLO

# imports required only inside run to avoid failure if package missing earlier
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
except Exception as e:
    raise SystemExit("Please install deep_sort_realtime: pip install deep_sort_realtime") from e

# -----------------------------
# Configuration
# -----------------------------
VIDEO_SOURCE = r"videoplayback - Trim.mp4"
CONFIDENCE_THRESHOLD = 0.4
IOU_THRESHOLD = 0.45
PERSON_CLOSE_THRESHOLD = 0.18
OBSTACLE_CLOSE_THRESHOLD = 0.16
ROAD_EDGE_COVER_THRESHOLD = 0.02
FRAME_WIDTH = 640
FRAME_HEIGHT = 360

# COCO-ish classes; you'll want to fine-tune for autorickshaw/pothole etc.
OBSTACLE_CLASSES = {"car", "truck", "bus", "motorbike", "bicycle", "person",
                    "cow", "dog", "horse", "sheep", "goat", "autorickshaw", "rickshaw"}

# -----------------------------
# Utility functions
# -----------------------------
def region_of_interest(img):
    """Return a masked image and the mask (same shape as img) for the lower trapezoid."""
    h, w = img.shape[:2]
    # create mask with same number of channels as input
    if img.ndim == 2:
        mask = np.zeros_like(img)
    else:
        mask = np.zeros_like(img)
    top_width_factor = 0.5
    top_y_factor = 0.55
    pts = np.array([[ 
        (int(w * 0.1), h),
        (int(w * 0.9), h),
        (int(w * (0.5 + top_width_factor/2)), int(h * top_y_factor)),
        (int(w * (0.5 - top_width_factor/2)), int(h * top_y_factor)),
    ]], dtype=np.int32)
    cv2.fillPoly(mask, pts, 255)
    masked = cv2.bitwise_and(img, mask)
    return masked, mask

def detect_lanes_and_road_presence(gray):
    """Return masked edges, roi mask, and Hough lines (if any)."""
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    masked_edges, mask = region_of_interest(edges)
    lines = cv2.HoughLinesP(masked_edges, rho=1, theta=np.pi/180, threshold=30, minLineLength=40, maxLineGap=20)
    return masked_edges, mask, lines

def _roi_pixel_count(roi_mask):
    """Return number of ROI pixels robustly whether mask is 2D or 3-channel."""
    if roi_mask is None:
        return 0
    if roi_mask.ndim == 3:
        return np.count_nonzero(roi_mask[:, :, 0])
    return np.count_nonzero(roi_mask)

def decision_logic(detections, frame_shape, road_edge_mask, roi_mask=None):
    """Simple decision logic using edges inside ROI."""
    h, w = frame_shape[:2]
    decision = "KEEP_GOING"
    reasons = []

    roi_edge_pixels = np.count_nonzero(road_edge_mask > 0)
    roi_pixels = _roi_pixel_count(roi_mask) if roi_mask is not None else (h * w)
    roi_area = max(roi_pixels, 1)
    edge_fraction = roi_edge_pixels / roi_area

    if edge_fraction < ROAD_EDGE_COVER_THRESHOLD:
        decision = "SLOW_DOWN"
        reasons.append(f"Road edges low ({edge_fraction:.4f}) — uncertain road")

    critical_zone_y = int(h * 0.6)
    close_person = False
    close_obstacle = False

    for det in detections:
        name = det["name"].lower()
        x1,y1,x2,y2 = det["bbox"]
        bbox_h = (y2 - y1) / h
        bbox_bottom = y2

        if name == "person":
            if bbox_bottom > critical_zone_y and bbox_h >= PERSON_CLOSE_THRESHOLD:
                decision = "STOP"
                reasons.append(f"Person very close (h={bbox_h:.2f})")
                close_person = True
                break
            elif bbox_bottom > critical_zone_y:
                decision = "SLOW_DOWN"
                reasons.append(f"Person ahead (h={bbox_h:.2f})")
                close_person = True

        elif name in {"car","truck","bus","motorbike","bicycle","autorickshaw","rickshaw"}:
            if bbox_bottom > critical_zone_y and bbox_h >= OBSTACLE_CLOSE_THRESHOLD:
                if decision != "STOP":
                    decision = "SLOW_DOWN"
                reasons.append(f"Vehicle close: {name} (h={bbox_h:.2f})")
                close_obstacle = True

        # animals
        elif name in {"cow","dog","horse","sheep","goat"}:
            if bbox_bottom > critical_zone_y and bbox_h >= 0.14:
                decision = "STOP"
                reasons.append(f"Animal very close ({name})")
                close_obstacle = True
                break

    if edge_fraction < (ROAD_EDGE_COVER_THRESHOLD / 2) and (close_person or close_obstacle):
        decision = "STOP"
        reasons.append("Low road confidence + obstacle -> STOP")

    if decision == "KEEP_GOING":
        reasons.append("Clear: no close obstacles, road looks OK")

    return decision, reasons

def decision_logic_for_india(detections, frame_shape, road_edge_mask, roi_mask, road_seg_mask=None):
    """More conservative logic for Indian road conditions (supports optional segmentation mask)."""
    h, w = frame_shape[:2]
    decision = "KEEP_GOING"
    reasons = []

    roi_edge_pixels = np.count_nonzero(road_edge_mask > 0)
    roi_pixels = _roi_pixel_count(roi_mask) if roi_mask is not None else (h * w)
    edge_fraction = roi_edge_pixels / max(roi_pixels, 1)

    if edge_fraction < ROAD_EDGE_COVER_THRESHOLD:
        decision = "SLOW_DOWN"
        reasons.append(f"Low lane/road edges ({edge_fraction:.3f})")

    # segmentation based pothole / non-drivable region check
    if road_seg_mask is not None:
        # ensure road_seg_mask is binary 0/255 or 0/1
        seg_mask = road_seg_mask.copy()
        if seg_mask.max() <= 1:
            seg_mask = (seg_mask * 255).astype('uint8')
        h0 = int(h * 0.55)
        central_patch = seg_mask[h0:h, int(w*0.3):int(w*0.7)]
        nonzero = np.count_nonzero(central_patch > 0)
        frac = nonzero / (central_patch.size + 1e-6)
        if frac > 0.02:
            decision = "SLOW_DOWN"
            reasons.append("Segmentation indicates non-drivable patch / pothole ahead")

    critical_y = int(h * 0.6)
    for det in detections:
        name = det["name"].lower()
        x1,y1,x2,y2 = det["bbox"]
        bbox_h = (y2 - y1) / h
        bottom = y2

        # classify
        if name in ("motorcycle","bicycle"):
            key = "two_wheeler"
        elif name in ("cow","dog","horse","sheep","goat"):
            key = "animal"
        elif "rickshaw" in name or "autorickshaw" in name:
            key = "autorickshaw"
        elif name == "person":
            key = "person"
        else:
            key = "vehicle"

        # immediate stop rules
        if (key == "person" or key == "animal") and bottom > critical_y and bbox_h >= 0.14:
            decision = "STOP"
            reasons.append(f"{key.capitalize()} very close (h={bbox_h:.2f})")
            return decision, reasons

        if key == "autorickshaw" and bottom > critical_y and bbox_h >= 0.16:
            decision = "STOP"
            reasons.append("Autorickshaw very close -> STOP")
            return decision, reasons

        if key == "two_wheeler" and bottom > critical_y and bbox_h >= 0.18:
            if decision != "STOP":
                decision = "SLOW_DOWN"
                reasons.append("Two-wheeler close -> SLOW_DOWN")

    total_close = sum(1 for d in detections if d["bbox"][3] > critical_y)
    if total_close >= 3 and decision != "STOP":
        decision = "SLOW_DOWN"
        reasons.append(f"Crowded ahead ({total_close} objects)")

    if edge_fraction < (ROAD_EDGE_COVER_THRESHOLD / 2) and total_close > 0:
        decision = "STOP"
        reasons.append("Low lane confidence + obstacles -> STOP")

    if decision == "KEEP_GOING":
        reasons.append("Path looks clear for now")

    return decision, reasons

# -----------------------------
# Main run (YOLOv8) with GPU support
# -----------------------------
def run(video_source=None, custom_detector=None, custom_segmenter=None, headless=False, device=None):
    """
    YOLOv8 run() with DeepSORT tracking integrated.
    device: 'cuda' / 'cuda:0' / 'cpu' or None (auto-detect)
    """

    MIN_TRACK_CONFIRM = 3        # frames a track must be seen before it counts as active
    MAX_AGE = 30                 # DeepSort max age for tracks

    # determine device
    if device is None:
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        DEVICE = device
    print("Using device:", DEVICE)
    # enable cudnn benchmark for improved perf on GPU
    if DEVICE.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    cap_src = video_source if video_source is not None else VIDEO_SOURCE
    if isinstance(cap_src, str) and cap_src.isdigit():
        cap_src = int(cap_src)

    cap = cv2.VideoCapture(cap_src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Error: cannot open video source '{cap_src}'.")
        return

    # output path
    try:
        if isinstance(cap_src, str) and os.path.exists(cap_src):
            base, _ = os.path.splitext(cap_src)
            out_path = f"{base}_yolov8_out_tracked.mp4"
        else:
            out_path = "webcam_yolov8_out_tracked.mp4"
    except Exception:
        out_path = "yolov8_output_tracked.mp4"

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps is None or src_fps <= 0 or np.isnan(src_fps):
        src_fps = 20.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(out_path, fourcc, src_fps, (FRAME_WIDTH, FRAME_HEIGHT))

    # load detector (YOLOv8) and move to device
    det_model_path = custom_detector if custom_detector else "yolov8x.pt"
    print(f"Loading YOLOv8 detection model: {det_model_path} ...")
    det = YOLO(det_model_path)
    try:
        det.to(DEVICE)
    except Exception:
        # some versions manage device through predict() arg; ignore if .to() fails
        pass

    seg = None
    if custom_segmenter:
        print(f"Loading segmentation model: {custom_segmenter} ...")
        seg = YOLO(custom_segmenter)
        try:
            seg.to(DEVICE)
        except Exception:
            pass

    # initialize DeepSort tracker (CPU by default)
    tracker = DeepSort(max_age=MAX_AGE)

    # track confirmation counts (track_id -> consecutive confirmed frames)
    track_confirm_counts = {}

    print(f"Processing '{cap_src}' -> '{out_path}' | FPS source: {src_fps:.2f}")
    prev_time = time.time()
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            img_bgr = frame.copy()

            # DETECTION (pass device parameter for predict)
            # ultralytics YOLO.predict accepts device='cuda' or 'cpu' (and 'cuda:0')
            results = det.predict(source=img_bgr, conf=CONFIDENCE_THRESHOLD,
                                  imgsz=max(FRAME_WIDTH, FRAME_HEIGHT),
                                  device=DEVICE, verbose=False)
            detections = []
            r = results[0]
            if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
                for box in r.boxes:
                    try:
                        xyxy = box.xyxy.cpu().numpy().astype(int).reshape(-1)
                        x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                    except Exception:
                        continue
                    try:
                        conf = float(box.conf.cpu().numpy())
                    except Exception:
                        conf = float(box.conf)
                    try:
                        cls_id = int(box.cls.cpu().numpy())
                    except Exception:
                        cls_id = int(box.cls)
                    name = r.names.get(cls_id, str(cls_id)).lower()

                    # keep all detections but only certain classes are 'obstacles' later
                    detections.append({"name": name, "conf": conf, "bbox": (x1, y1, x2, y2)})

            # TRACKING: prepare detections in DeepSort format
            ds_dets = []
            for d in detections:
                x1,y1,x2,y2 = d["bbox"]
                ds_dets.append(([x1,y1,x2,y2], float(d["conf"]), d["name"]))

            tracks = tracker.update_tracks(ds_dets, frame=frame)  # returns list of Track objects

            # Build tracked detections list; update confirmation counts
            detections_tracked = []
            active_track_ids = set()
            for t in tracks:
                if not t.is_confirmed():
                    continue
                tid = t.track_id
                ltrb = t.to_ltrb()
                x1, y1, x2, y2 = map(int, ltrb)
                cls_name = None
                try:
                    cls_name = t.det_class.lower() if hasattr(t, "det_class") and t.det_class is not None else None
                except Exception:
                    cls_name = None
                try:
                    det_conf = float(t.det_conf) if hasattr(t, "det_conf") and t.det_conf is not None else 0.0
                except Exception:
                    det_conf = 0.0

                if cls_name is None:
                    for d in detections:
                        dx1,dy1,dx2,dy2 = d["bbox"]
                        if abs(dx1-x1)<=6 and abs(dy1-y1)<=6 and abs(dx2-x2)<=6 and abs(dy2-y2)<=6:
                            cls_name = d["name"]
                            det_conf = d["conf"]
                            break
                if cls_name is None:
                    cls_name = "obj"

                prev_count = track_confirm_counts.get(tid, 0)
                track_confirm_counts[tid] = prev_count + 1

                confirm_count = track_confirm_counts[tid]
                active = confirm_count >= MIN_TRACK_CONFIRM
                if active:
                    active_track_ids.add(tid)

                detections_tracked.append({
                    "track_id": tid,
                    "name": cls_name,
                    "conf": det_conf,
                    "bbox": (x1, y1, x2, y2),
                    "confirm_count": confirm_count,
                    "active": active
                })

                color = (0,255,0) if cls_name == "person" else (0,165,255)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.putText(frame, f"{cls_name}-{tid} c{confirm_count}", (x1, max(y1-6,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # cleanup confirm counts for missing tracks
            current_confirmed_ids = {t.track_id for t in tracks if t.is_confirmed()}
            for tid in list(track_confirm_counts.keys()):
                if tid not in current_confirmed_ids:
                    track_confirm_counts[tid] = max(0, track_confirm_counts[tid] - 1)
                    if track_confirm_counts[tid] == 0:
                        del track_confirm_counts[tid]

            # optional segmentation for road/pothole (run on same DEVICE)
            road_mask = None
            if seg is not None:
                sres = seg.predict(source=img_bgr, imgsz=max(FRAME_WIDTH, FRAME_HEIGHT), conf=0.35, device=DEVICE, verbose=False)
                s = sres[0]
                if hasattr(s, "masks") and s.masks is not None:
                    try:
                        mask_arr = s.masks.data.cpu().numpy()
                        combined = np.any(mask_arr > 0.5, axis=0).astype('uint8') * 255
                        road_mask = cv2.resize(combined, (FRAME_WIDTH, FRAME_HEIGHT))
                        overlay = frame.copy()
                        overlay[road_mask > 0] = (overlay[road_mask > 0] * 0.6 + np.array([0,255,0]) * 0.4).astype('uint8')
                        frame = cv2.addWeighted(frame, 0.85, overlay, 0.15, 0)
                    except Exception:
                        road_mask = None

            # lane/edge heuristic
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            masked_edges, roi_mask, lines = detect_lanes_and_road_presence(gray)
            if lines is not None:
                for l in lines:
                    x1,y1,x2,y2 = l[0]
                    cv2.line(frame, (x1,y1), (x2,y2), (255,0,0), 2)

            # Decision: use only active tracked objects for making decisions (stable)
            active_detections = [ { "name": d["name"], "conf": d["conf"], "bbox": d["bbox"] }
                                  for d in detections_tracked if d["active"] and d["name"] in OBSTACLE_CLASSES ]

            if len(active_detections) == 0:
                active_detections = []

            decision, reasons = decision_logic_for_india(active_detections, frame.shape, masked_edges, roi_mask, road_mask)

            # draw ROI outline for visualization
            _, roi_mask_draw = region_of_interest(np.zeros_like(frame))
            roi_gray = roi_mask_draw
            if roi_gray.ndim == 3:
                roi_gray = cv2.cvtColor(roi_gray, cv2.COLOR_BGR2GRAY)
            contours, _ = cv2.findContours(roi_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(frame, contours, -1, (50,50,50), 2)

            # text
            cv2.putText(frame, f"DECISION: {decision}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            y0 = 50
            for rtxt in reasons[:4]:
                cv2.putText(frame, "- " + rtxt, (10,y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230,230,230), 1)
                y0 += 16

            # fps
            now = time.time()
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 1e-6 else 0.0
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (FRAME_WIDTH-100, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1)

            out_writer.write(frame)
            frame_idx += 1

            if not headless:
                cv2.imshow("YOLOv8 Road & Obstacle Detection (tracked)", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("User interrupted (q).")
                    break

    except KeyboardInterrupt:
        print("Interrupted by user (KeyboardInterrupt).")

    finally:
        cap.release()
        out_writer.release()
        cv2.destroyAllWindows()
        print(f"Finished. Frames processed: {frame_idx}. Output saved to: {out_path}")

if __name__ == "__main__":
    # run with your video path; change headless=True if running on server/no display
    # Optionally force device: run(..., device='cuda:0') or device='cpu'
    run(video_source=VIDEO_SOURCE, headless=False, device='cuda:0')