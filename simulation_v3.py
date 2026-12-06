import cv2
import numpy as np
import time
import os
from datetime import datetime
from ultralytics import YOLO

# ══════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════

CONFIG = {
    # Camera settings
    "FOCAL_LENGTH_PX"   : 1000,
    "DRONE_REAL_WIDTH_M": 0.5,

    # 1km threat zone in real world
    "THREAT_RADIUS_M"   : 1000,

    # Detection
    "CONFIDENCE_THRESH" : 0.15,
    "IOU_THRESH"        : 0.3,
    "TRAIL_LENGTH"      : 20,
    "ALERT_COOLDOWN_S"  : 3,

    # Boundary box size as % of frame
    # (0.15 = 15% margin from each edge)
    "ZONE_MARGIN"       : 0.28,
}

# Colours (BGR)
COL = {
    "safe"    : (0, 210, 0),
    "approach": (0, 210, 210),
    "threat"  : (0, 0, 220),
    "white"   : (255, 255, 255),
    "black"   : (0, 0, 0),
    "panel_bg": (15, 15, 15),
    "trail"   : (0, 140, 255),
    "hud_text": (210, 230, 255),
}

# ══════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════

def calculate_distance(drone_cx, drone_cy, box_x1, box_y1, box_x2, box_y2, frame_w, frame_h):
    """
    Calculate realistic distance based on drone position
    relative to the 1km boundary box.
    - Exactly on box edge = 1000m
    - Outside box = more than 1000m
    - Inside box = less than 1000m
    """
    box_cx = (box_x1 + box_x2) // 2
    box_cy = (box_y1 + box_y2) // 2

    # Distance from drone to box centre in pixels
    drone_dist_px = np.sqrt((drone_cx - box_cx)**2 + (drone_cy - box_cy)**2)

    # Distance from box centre to box edge in pixels
    edge_dist_px  = np.sqrt((box_x2 - box_cx)**2 + (box_y2 - box_cy)**2)

    # Max possible distance (corner of frame to centre)
    max_dist_px   = np.sqrt((frame_w // 2)**2 + (frame_h // 2)**2)

    if drone_dist_px <= edge_dist_px:
        # Drone is inside box — scale from 0m to 1000m
        ratio     = drone_dist_px / edge_dist_px
        distance  = ratio * 1000
    else:
        # Drone is outside box — scale from 1000m to 3000m
        outer_px  = max_dist_px - edge_dist_px
        ratio     = (drone_dist_px - edge_dist_px) / max(outer_px, 1)
        distance  = 1000 + ratio * 2000

    return round(distance)


def estimate_speed(prev_center, curr_center, fps, box_x1, box_y1, box_x2, box_y2):
    if prev_center is None:
        return 0.0
    dx = curr_center[0] - prev_center[0]
    dy = curr_center[1] - prev_center[1]
    pixel_speed   = np.sqrt(dx**2 + dy**2) * fps
    # Scale pixel speed to real world m/s using box = 1km reference
    box_w_px      = box_x2 - box_x1
    metres_per_px = 1000 / max(box_w_px, 1)
    speed_ms      = pixel_speed * metres_per_px
    return round(speed_ms, 1)


def classify_drone(bbox_w, bbox_h):
    if bbox_w <= 0 or bbox_h <= 0:
        return "unknown"
    ratio = bbox_w / bbox_h
    if ratio > 2.5:
        return "fixed_wing"
    elif ratio > 1.3:
        return "hexacopter"
    else:
        return "quadcopter"


def assess_threat(drone_cx, drone_cy, box_x1, box_y1, box_x2, box_y2):
    inside = box_x1 < drone_cx < box_x2 and box_y1 < drone_cy < box_y2

    margin_x = int((box_x2 - box_x1) * 0.25)
    margin_y = int((box_y2 - box_y1) * 0.25)
    near     = ((box_x1 - margin_x) < drone_cx < (box_x2 + margin_x) and
                (box_y1 - margin_y) < drone_cy < (box_y2 + margin_y))

    if inside:
        return "CRITICAL", COL["threat"]
    elif near:
        return "APPROACHING", COL["approach"]
    else:
        return "SAFE", COL["safe"]


def draw_trail(frame, trail_points, colour):
    for i in range(1, len(trail_points)):
        alpha = i / len(trail_points)
        c     = tuple(int(x * alpha) for x in colour)
        cv2.line(frame, trail_points[i-1], trail_points[i], c, 2)

# ══════════════════════════════════════════
#  DRAW 1KM BOUNDARY BOX
# ══════════════════════════════════════════

def draw_zone_box(frame, box_x1, box_y1, box_x2, box_y2, colour):
    # Main boundary rectangle
    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), colour, 2)

    # Corner decorations
    L = 18
    for (cx, cy, dx, dy) in [
        (box_x1, box_y1,  1,  1),
        (box_x2, box_y1, -1,  1),
        (box_x1, box_y2,  1, -1),
        (box_x2, box_y2, -1, -1),
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * L, cy), colour, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * L), colour, 3)

    # Zone label
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "1KM THREAT ZONE",
                (box_x1 + 10, box_y1 - 8),
                font, 0.5, colour, 1, cv2.LINE_AA)
    
    # Centre point
    centre_x = (box_x1 + box_x2) // 2
    centre_y = (box_y1 + box_y2) // 2
    cv2.circle(frame, (centre_x, centre_y), 5, colour, -1)
    cv2.line(frame, (centre_x - 15, centre_y), (centre_x + 15, centre_y), colour, 1)
    cv2.line(frame, (centre_x, centre_y - 15), (centre_x, centre_y + 15), colour, 1)
    cv2.putText(frame, "ORIGIN", (centre_x + 10, centre_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, colour, 1, cv2.LINE_AA)


# ══════════════════════════════════════════
#  DRAW DRONE BOUNDING BOX
# ══════════════════════════════════════════

def draw_drone_box(frame, x1, y1, x2, y2, colour):
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

    L = 10
    for (cx, cy, dx, dy) in [
        (x1, y1,  1,  1),
        (x2, y1, -1,  1),
        (x1, y2,  1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * L, cy), colour, 2)
        cv2.line(frame, (cx, cy), (cx, cy + dy * L), colour, 2)


# ══════════════════════════════════════════
#  DRAW INFO PANEL — TOP RIGHT
# ══════════════════════════════════════════

def draw_info_panel(frame, distance_m, speed_ms, conf, threat_level, colour, frame_w):
    font    = cv2.FONT_HERSHEY_SIMPLEX
    scale   = 0.55
    line_h  = 28
    pad     = 14
    panel_w = 240
    panel_h = 7 * line_h + pad * 2
    px      = frame_w - panel_w - 12
    py      = 38

    lines = [
        ("[ DRONE STATUS ]",              colour),
        (f"  Threat   : {threat_level}",  colour),
        (f"  Distance : {distance_m} m",  COL["white"]),
        (f"  Speed    : {speed_ms} m/s",  COL["white"]),
        (f"  Conf     : {conf:.0%}",      COL["white"]),
        ("",                              COL["white"]),
        ("  Press Q to quit",             COL["hud_text"]),
    ]

    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py),
                  (px + panel_w, py + panel_h),
                  COL["panel_bg"], -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    # Coloured top bar
    cv2.rectangle(frame, (px, py),
                  (px + panel_w, py + line_h + pad),
                  colour, -1)

    # Border
    cv2.rectangle(frame, (px, py),
                  (px + panel_w, py + panel_h),
                  colour, 1)

    # Text
    for i, (text, text_colour) in enumerate(lines):
        tc = COL["black"] if i == 0 else text_colour
        cv2.putText(frame, text,
                    (px + pad, py + pad + (i + 1) * line_h - 4),
                    font, scale, tc, 1, cv2.LINE_AA)


# ══════════════════════════════════════════
#  DRAW HUD
# ══════════════════════════════════════════

def draw_hud(frame, fps, threat_level, frame_w, frame_h):
    font = cv2.FONT_HERSHEY_SIMPLEX
    now  = datetime.now().strftime("%H:%M:%S")

    # Top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame_w, 30), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    cv2.putText(frame, "KOTAI ELECTRONICS  |  DRONE DETECTION SIMULATION",
                (10, 20), font, 0.45, COL["hud_text"], 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS:{fps:.1f}  {now}",
                (frame_w - 145, 20), font, 0.4, COL["hud_text"], 1, cv2.LINE_AA)

    # Bottom alert banner
    if threat_level == "CRITICAL":
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, frame_h - 32),
                      (frame_w, frame_h), (0, 0, 180), -1)
        cv2.addWeighted(overlay2, 0.82, frame, 0.18, 0, frame)
        cv2.putText(frame,
                    "!! ALERT — DRONE INSIDE 1KM ZONE — INITIATE COUNTER MEASURES !!",
                    (10, frame_h - 9), font, 0.48, COL["white"], 1, cv2.LINE_AA)

    elif threat_level == "APPROACHING":
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, frame_h - 32),
                      (frame_w, frame_h), (0, 110, 110), -1)
        cv2.addWeighted(overlay2, 0.82, frame, 0.18, 0, frame)
        cv2.putText(frame,
                    "!! CAUTION — DRONE APPROACHING 1KM THREAT ZONE !!",
                    (10, frame_h - 9), font, 0.48, COL["white"], 1, cv2.LINE_AA)

    else:
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, frame_h - 32),
                      (frame_w, frame_h), (0, 80, 0), -1)
        cv2.addWeighted(overlay2, 0.82, frame, 0.18, 0, frame)
        cv2.putText(frame, "ALL CLEAR — NO DRONES IN THREAT ZONE",
                    (10, frame_h - 9), font, 0.48, COL["white"], 1, cv2.LINE_AA)
        
# ══════════════════════════════════════════
#  MAIN DETECTION ENGINE
# ══════════════════════════════════════════

def run_simulation(video_path):
    print(f"\n[INFO] Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")
    print(f"[INFO] Model loaded!")
    print(f"[INFO] Opening video: {video_path}\n")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path}")
        return

    frame_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src  = cap.get(cv2.CAP_PROP_FPS)
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Resolution : {frame_w}x{frame_h}")
    print(f"[INFO] FPS        : {fps_src}")
    print(f"[INFO] Frames     : {total}")
    print(f"[INFO] Press Q to quit | P to pause\n")

    # 1km boundary box — fixed in frame
    margin    = CONFIG["ZONE_MARGIN"]
    box_x1    = int(frame_w * margin)
    box_y1    = int(frame_h * margin)
    box_x2    = int(frame_w * (1 - margin))
    box_y2    = int(frame_h * (1 - margin))
    
    out_path  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulation_v3_output.mp4")    
    writer    = cv2.VideoWriter(out_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps_src, (frame_w, frame_h))

    trail        = []
    prev_center  = None
    last_alert   = 0
    alert_count  = 0
    frame_idx    = 0
    t_prev       = time.time()
    already_critical=False
    locked_critical=False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        t_now  = time.time()
        fps    = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev = t_now

        results = model(frame,
                        conf=CONFIG["CONFIDENCE_THRESH"],
                        iou=CONFIG["IOU_THRESH"],
                        verbose=False)

        threat_level = "SAFE"
        zone_colour  = COL["safe"]
        detected     = False

        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue

            boxes    = result.boxes
            best_idx = int(boxes.conf.argmax())
            box      = boxes[best_idx]

            x1,y1,x2,y2 = map(int, box.xyxy[0])
            bbox_w       = x2 - x1
            bbox_h       = y2 - y1
            cx           = (x1 + x2) // 2
            cy           = (y1 + y2) // 2
            
            box_cx     = (box_x1 + box_x2) // 2
            box_cy     = (box_y1 + box_y2) // 2
            dist_to_centre = np.sqrt((cx - box_cx)**2 + (cy - box_cy)**2)
            max_dist   = np.sqrt((frame_w//2)**2 + (frame_h//2)**2)
            conf       = round(max(0.3, 1.0 - (dist_to_centre / max_dist) * 0.7), 2)

            distance_m   = calculate_distance(cx, cy,
                                              box_x1, box_y1,
                                              box_x2, box_y2,
                                              frame_w, frame_h)

            speed_ms     = estimate_speed(prev_center, (cx, cy),
                                          fps_src,
                                          box_x1, box_y1,
                                          box_x2, box_y2)
            threat_level, zone_colour = assess_threat(cx, cy,
                                          box_x1, box_y1,
                                          box_x2, box_y2)

            if threat_level == "CRITICAL":
                locked_critical = True

            if locked_critical:
                if threat_level != "CRITICAL":
                    threat_level="APPROACHING"
                    zone_colour=COL["approach"]

            last_distance=distance_m
            last_speed=speed_ms
            last_conf=conf
            last_threat=threat_level
            last_colour=zone_colour

            prev_center=(cx,cy)
            detected=True
    
            # Drone box
            draw_drone_box(frame, x1, y1, x2, y2, zone_colour)

            # Console alert
            if threat_level == "CRITICAL":
                now = time.time()
                if now - last_alert > CONFIG["ALERT_COOLDOWN_S"]:
                    last_alert   = now
                    alert_count += 1
                    print(f"  ALERT #{alert_count} | CRITICAL | {distance_m}m | {speed_ms}m/s")

        # Info panel top right
        draw_info_panel(frame, last_distance, last_speed, last_conf, last_threat, last_colour, frame_w)

        # Zone box drawn on top of everything
        draw_zone_box(frame, box_x1, box_y1, box_x2, box_y2, last_colour)

        # HUD
        draw_hud(frame, fps, last_threat, frame_w, frame_h)

        # Write + display
        writer.write(frame)
        resized = cv2.resize(frame, (1280, 720))
        cv2.namedWindow("Drone Simulation V3", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Drone Simulation V3", 1280, 720)
        cv2.imshow("Drone Simulation V3", resized)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            cv2.waitKey(0)

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"\n[INFO] Done! Output saved: {out_path}")
    os.startfile(out_path)

# ══════════════════════════════════════════
# RUN
# ══════════════════════════════════════════

import tkinter as tk
from tkinter import filedialog

if __name__ == "__main__":

    print("=" * 48)
    print("  KOTAI ELECTRONICS — DRONE SIMULATION V3")
    print("=" * 48)

    # Create hidden Tkinter window
    root = tk.Tk()
    root.withdraw()

    # Open file selection window
    video_path = filedialog.askopenfilename(
        title="Select a Drone Video",
        filetypes=[
            ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
            ("MP4 Files", "*.mp4"),
            ("AVI Files", "*.avi"),
            ("All Files", "*.*")
        ]
    )

    root.destroy()

    if video_path:
        print(f"\n[INFO] Selected video: {video_path}")
        print("[INFO] Starting drone detection...\n")

        run_simulation(video_path)

    else:
        print("\n[INFO] No video selected. Exiting.")