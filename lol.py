import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import pygame
import time

# ==========================================
# 1. 초기 설정
# ==========================================
pygame.mixer.init()

MODEL_PATH = "hand_landmarker.task"

options = mp_vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
    (0,17),(5,9),(9,13),(13,17)
]

DRAW_COLORS = [
    (255, 120,  80),
    ( 80, 220, 120),
    ( 80, 120, 255),
    (255, 220,  60),
    (220,  80, 255),
    ( 60, 220, 255),
]

EXTRUDE_MAX_PX = 55  # 최대 돌출 픽셀

# ==========================================
# 2. 보조 함수
# ==========================================
def is_hand_closed(landmarks):
    wrist = landmarks[0]
    folded = 0
    for tip_idx, pip_idx in [(8,6),(12,10),(16,14),(20,18)]:
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        if ((tip.x-wrist.x)**2+(tip.y-wrist.y)**2) < \
           ((pip.x-wrist.x)**2+(pip.y-wrist.y)**2):
            folded += 1
    return folded >= 3

def is_pointing(landmarks):
    wrist = landmarks[0]
    tip8, pip6 = landmarks[8], landmarks[6]
    index_up = ((tip8.x-wrist.x)**2+(tip8.y-wrist.y)**2) > \
               ((pip6.x-wrist.x)**2+(pip6.y-wrist.y)**2)
    folded = 0
    for tip_idx, pip_idx in [(12,10),(16,14),(20,18)]:
        tip, pip = landmarks[tip_idx], landmarks[pip_idx]
        if ((tip.x-wrist.x)**2+(tip.y-wrist.y)**2) < \
           ((pip.x-wrist.x)**2+(pip.y-wrist.y)**2):
            folded += 1
    return index_up and folded >= 2

def is_open_palm(landmarks):
    """손가락 3개 이상 펴진 손바닥"""
    wrist = landmarks[0]
    extended = 0
    for tip_idx, pip_idx in [(8,6),(12,10),(16,14),(20,18)]:
        tip, pip = landmarks[tip_idx], landmarks[pip_idx]
        if ((tip.x-wrist.x)**2+(tip.y-wrist.y)**2) > \
           ((pip.x-wrist.x)**2+(pip.y-wrist.y)**2):
            extended += 1
    return extended >= 3

def get_palm_info(landmarks, h, w):
    """
    2D 좌표로 손바닥 회전각 추정.
    손목→중지 방향의 수직축에 투영된 너클 폭이 줄어드는 것으로 회전 감지.
    Returns (angle_deg, extrusion_dir, hull)
    """
    wrist_x, wrist_y = landmarks[0].x,  landmarks[0].y
    idx_x,   idx_y   = landmarks[5].x,  landmarks[5].y
    mid_x,   mid_y   = landmarks[9].x,  landmarks[9].y
    pnk_x,   pnk_y   = landmarks[17].x, landmarks[17].y

    # 손목→중지 방향 단위벡터 (손의 "위" 방향)
    up = np.array([mid_x - wrist_x, mid_y - wrist_y])
    up_len = max(np.linalg.norm(up), 1e-6)
    up_norm = up / up_len
    # 수직 방향 (손바닥 가로축)
    across = np.array([-up_norm[1], up_norm[0]])

    # 검지MCP → 새끼MCP 벡터를 가로축에 투영 = 현재 보이는 손 폭
    knuckle = np.array([pnk_x - idx_x, pnk_y - idx_y])
    apparent_width   = abs(float(np.dot(knuckle, across)))
    actual_knuckle   = max(float(np.linalg.norm(knuckle)), 1e-6)

    # ratio: 1=정면, 0=90° 회전
    ratio = np.clip(apparent_width / actual_knuckle, 0.0, 1.0)
    angle = float(np.degrees(np.arccos(ratio)))

    # 돌출 방향: 가로축(across) 고정 — 회전이 깊어질수록 이 방향으로 돌출
    extrusion_dir = across.copy()

    # 컨벡스헐
    pts = np.array([[int(lm.x*w), int(lm.y*h)] for lm in landmarks], dtype=np.int32)
    hull = cv2.convexHull(pts)

    return angle, extrusion_dir, hull

def draw_landmarks(frame, landmarks, h, w):
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0,255,0), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255,255,255), -1)

def get_centroid(stroke):
    arr = np.array(stroke, dtype=float)
    return (arr[:,0].mean(), arr[:,1].mean())

def min_dist_to_stroke(pt, stroke):
    arr = np.array(stroke, dtype=float)
    diffs = arr - np.array(pt, dtype=float)
    return float(np.sqrt((diffs**2).sum(axis=1)).min())

def find_nearest_shape(pos, shapes, threshold=80.0):
    best_idx, best_dist = None, threshold
    for idx, shape in enumerate(shapes):
        if len(shape["stroke"]) < 2:
            continue
        d = min_dist_to_stroke(pos, shape["stroke"])
        if d < best_dist:
            best_dist = d
            best_idx = idx
    return best_idx

def point_in_hull(pt, hull):
    return cv2.pointPolygonTest(hull, (float(pt[0]), float(pt[1])), False) >= 0

def draw_3d_extrusion(frame, stroke, color, extrusion_dir, t):
    """도형을 돌출시켜 3D처럼 렌더링 (t: 0=평면, 1=최대 돌출)"""
    depth = t * EXTRUDE_MAX_PX
    ex = int(extrusion_dir[0] * depth)
    ey = int(extrusion_dir[1] * depth)

    back = [(x + ex, y + ey) for x, y in stroke]

    dark  = tuple(int(c * 0.35) for c in color)
    side  = tuple(int(c * 0.65) for c in color)

    # 뒷면
    if len(back) > 1:
        pts_b = np.array(back, dtype=np.int32).reshape(-1,1,2)
        cv2.polylines(frame, [pts_b], False, dark, 2, cv2.LINE_AA)

    # 옆면 연결선
    n = len(stroke)
    step = max(1, n // 18)
    for i in range(0, n, step):
        cv2.line(frame, stroke[i], back[i], side, 1, cv2.LINE_AA)
    cv2.line(frame, stroke[0],  back[0],  side, 2, cv2.LINE_AA)
    cv2.line(frame, stroke[-1], back[-1], side, 2, cv2.LINE_AA)

    # 앞면 (맨 위)
    pts_f = np.array(stroke, dtype=np.int32).reshape(-1,1,2)
    cv2.polylines(frame, [pts_f], False, color, 3, cv2.LINE_AA)

# ==========================================
# 3. 상태 변수
# ==========================================
shapes = []
current_stroke = []
color_idx = 0

grabbed_idx = None
grab_offset = (0, 0)

transform_ref_dist  = 1.0
transform_ref_angle = 0.0
transform_ref_stroke = []

prev_right_closed = False
prev_both_fists   = False

# ==========================================
# 4. 메인 루프
# ==========================================
cap = cv2.VideoCapture(0)
start_time = time.time()

with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb_frame   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image    = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        left_pointing  = False
        left_fist      = False
        right_closed   = False

        left_index_pos = None
        left_pos       = None
        right_pos      = None

        palm_angle   = 0.0
        palm_extrude = np.array([1.0, 0.0])
        palm_hull    = None

        if result.hand_landmarks:
            for i, landmarks in enumerate(result.hand_landmarks):
                label = result.handedness[i][0].category_name
                actual_hand = "Right" if label == "Left" else "Left"

                draw_landmarks(frame, landmarks, h, w)

                tip8  = landmarks[8]
                mcp9  = landmarks[9]
                tip_px  = int(tip8.x * w);  tip_py  = int(tip8.y * h)
                mcp_px  = int(mcp9.x * w);  mcp_py  = int(mcp9.y * h)

                if actual_hand == "Left":
                    if is_pointing(landmarks):
                        left_pointing = True
                        left_index_pos = (tip_px, tip_py)
                    elif is_hand_closed(landmarks):
                        left_fist = True
                        left_pos  = (mcp_px, mcp_py)
                    elif is_open_palm(landmarks):
                        a, e, hull = get_palm_info(landmarks, h, w)
                        if hull is not None and a > palm_angle:
                            palm_angle, palm_extrude, palm_hull = a, e, hull
                else:
                    if is_hand_closed(landmarks):
                        right_closed = True
                        right_pos = (mcp_px, mcp_py)
                    elif is_open_palm(landmarks):
                        a, e, hull = get_palm_info(landmarks, h, w)
                        if hull is not None and a > palm_angle:
                            palm_angle, palm_extrude, palm_hull = a, e, hull

        # ---- 왼손: 그리기 ----
        if left_pointing and left_index_pos:
            if not current_stroke or \
               np.hypot(left_index_pos[0]-current_stroke[-1][0],
                        left_index_pos[1]-current_stroke[-1][1]) > 5:
                current_stroke.append(left_index_pos)
        else:
            if len(current_stroke) > 5:
                shapes.append({
                    "color":  DRAW_COLORS[color_idx % len(DRAW_COLORS)],
                    "stroke": list(current_stroke)
                })
                color_idx += 1
            current_stroke = []

        both_fists = left_fist and right_closed

        # ---- 양손 주먹: 스케일 + 회전 ----
        if both_fists and left_pos and right_pos:
            dx = right_pos[0] - left_pos[0]
            dy = right_pos[1] - left_pos[1]
            cur_dist  = max(np.hypot(dx, dy), 1.0)
            cur_angle = np.arctan2(dy, dx)

            if not prev_both_fists:
                grabbed_idx = find_nearest_shape(right_pos, shapes)
                if grabbed_idx is not None:
                    transform_ref_dist  = cur_dist
                    transform_ref_angle = cur_angle
                    transform_ref_stroke = [(float(x), float(y))
                                            for x, y in shapes[grabbed_idx]["stroke"]]
            else:
                if grabbed_idx is not None:
                    scale       = cur_dist / transform_ref_dist
                    angle_delta = cur_angle - transform_ref_angle
                    cos_a, sin_a = np.cos(angle_delta), np.sin(angle_delta)
                    cx, cy = get_centroid(transform_ref_stroke)
                    new_stroke = []
                    for x, y in transform_ref_stroke:
                        rx, ry = (x-cx)*scale, (y-cy)*scale
                        rx, ry = rx*cos_a - ry*sin_a, rx*sin_a + ry*cos_a
                        new_stroke.append((int(cx+rx), int(cy+ry)))
                    shapes[grabbed_idx]["stroke"] = new_stroke

        # ---- 오른손만 주먹: 이동 ----
        elif right_closed and right_pos and not left_fist:
            if not prev_right_closed or prev_both_fists:
                grabbed_idx = find_nearest_shape(right_pos, shapes)
                if grabbed_idx is not None:
                    cx, cy = get_centroid(shapes[grabbed_idx]["stroke"])
                    grab_offset = (right_pos[0]-cx, right_pos[1]-cy)

            if grabbed_idx is not None:
                stroke = shapes[grabbed_idx]["stroke"]
                cx, cy = get_centroid(stroke)
                dx = int(right_pos[0] - grab_offset[0] - cx)
                dy = int(right_pos[1] - grab_offset[1] - cy)
                shapes[grabbed_idx]["stroke"] = [(x+dx, y+dy) for x, y in stroke]
        else:
            grabbed_idx = None

        prev_right_closed = right_closed
        prev_both_fists   = both_fists

        # 손바닥 90도 회전 → 3D 돌출 효과 (t: 0=평면, 1=최대)
        # 40°부터 서서히, 85°에서 최대
        # 30°부터 시작, 80°에서 최대
        extrude_t = float(np.clip((palm_angle - 30) / 50, 0.0, 1.0))
        active_3d = palm_hull is not None and extrude_t > 0.05

        # ---- 렌더링 ----
        for idx, shape in enumerate(shapes):
            stroke = shape["stroke"]
            if len(stroke) < 2:
                continue
            color = shape["color"]

            # 손바닥 안에 있고 회전 중이면 3D 렌더링
            if active_3d:
                cx, cy = get_centroid(stroke)
                if point_in_hull((cx, cy), palm_hull):
                    draw_3d_extrusion(frame, stroke, color, palm_extrude, extrude_t)
                    continue

            pts = np.array(stroke, dtype=np.int32).reshape(-1,1,2)
            thickness = 4 if idx == grabbed_idx else 3
            cv2.polylines(frame, [pts], False, color, thickness, cv2.LINE_AA)
            if idx == grabbed_idx:
                cx, cy = get_centroid(stroke)
                cv2.circle(frame, (int(cx), int(cy)), 10, color, -1)

        # 그리는 중인 스트로크
        if len(current_stroke) > 1:
            pts = np.array(current_stroke, dtype=np.int32).reshape(-1,1,2)
            cv2.polylines(frame, [pts], False, (200,200,255), 2, cv2.LINE_AA)

        # 왼손 포인팅 커서
        if left_index_pos:
            cv2.circle(frame, left_index_pos, 10, (0,220,255), -1)
            cv2.circle(frame, left_index_pos, 10, (255,255,255), 2)

        # 양손 주먹 피드백
        if both_fists and left_pos and right_pos:
            lx, ly = left_pos; rx, ry = right_pos
            cv2.line(frame, (lx,ly), (rx,ry), (255,200,50), 2, cv2.LINE_AA)
            cv2.circle(frame, left_pos,  22, (255,200,50), 3)
            cv2.circle(frame, right_pos, 22, (255,200,50), 3)
            if grabbed_idx is not None:
                deg = int(np.degrees(np.arctan2(ry-ly, rx-lx)))
                cv2.putText(frame, f"{deg}deg",
                            ((lx+rx)//2, (ly+ry)//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,200,50), 2, cv2.LINE_AA)
        elif right_closed and right_pos:
            ring_color = (0,255,120) if grabbed_idx is not None else (0,150,255)
            cv2.circle(frame, right_pos, 22, ring_color, 3)

        # 손바닥 3D 모드 시각화
        if active_3d and palm_hull is not None:
            alpha_frame = frame.copy()
            cv2.drawContours(alpha_frame, [palm_hull], 0, (180,120,255), -1)
            cv2.addWeighted(alpha_frame, 0.12, frame, 0.88, 0, frame)
            cv2.drawContours(frame, [palm_hull], 0, (180,120,255), 2)
            # 회전각 표시
            hull_center = palm_hull.mean(axis=0).astype(int)[0]
            cv2.putText(frame, f"3D {int(palm_angle)}deg",
                        tuple(hull_center),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,160,255), 2, cv2.LINE_AA)

        # UI
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (w,75), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        cv2.putText(frame,
            "L-point:DRAW | R-fist:MOVE | Both fists:SCALE+ROT | L-palm rotate:3D | C:clear | Q:quit",
            (10,22), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (220,220,220), 1, cv2.LINE_AA)

        if left_pointing:
            status = "[Drawing]"
        elif active_3d:
            status = f"[3D mode — {int(palm_angle)}°]"
        elif both_fists:
            status = "[Scale+Rotate]" if grabbed_idx is not None else "[Both fists — no target]"
        elif right_closed:
            status = "[Moving]" if grabbed_idx is not None else "[Fist — no target]"
        else:
            status = f"Shapes: {len(shapes)}"
        cv2.putText(frame, status, (10,52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100,230,100), 1, cv2.LINE_AA)

        cv2.imshow("Hand Draw & Move", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            shapes.clear()
            current_stroke = []
            color_idx = 0

cap.release()
cv2.destroyAllWindows()
pygame.quit()
