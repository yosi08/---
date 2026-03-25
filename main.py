import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import pygame
import os
import urllib.request
import ssl
import time

# ==========================================
# 1. 초기 설정 (Pygame 오디오)
# ==========================================
pygame.mixer.init()

chu_snd = pygame.mixer.Sound("chu.wav") if os.path.exists("chu.wav") else None
chuck_snd = pygame.mixer.Sound("chuck.wav") if os.path.exists("chuck.wav") else None

if not chu_snd or not chuck_snd:
    print("[주의] 'chu.wav' 또는 'chuck.wav' 파일이 없습니다. 화면 효과만 작동합니다.")

# ==========================================
# 2. MediaPipe 모델 다운로드 및 설정
# ==========================================
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("손 인식 모델 다운로드 중... (약 30MB)")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ctx = ssl._create_unverified_context()
    with urllib.request.urlopen(url, context=ctx) as response:
        with open(MODEL_PATH, "wb") as f:
            f.write(response.read())
    print("다운로드 완료!")

options = mp_vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

# 손 연결선 (랜드마크 인덱스 쌍)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
    (0,17),(5,9),(9,13),(13,17)
]

# ==========================================
# 3. 보조 함수 정의
# ==========================================
def is_hand_closed(landmarks):
    wrist = landmarks[0]
    folded = 0
    for tip_idx, pip_idx in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        dist_tip = (tip.x - wrist.x)**2 + (tip.y - wrist.y)**2
        dist_pip = (pip.x - wrist.x)**2 + (pip.y - wrist.y)**2
        if dist_tip < dist_pip:
            folded += 1
    return folded >= 3

def draw_landmarks(frame, landmarks, h, w):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255, 255, 255), -1)

def make_pill_poly(cx, cy, half_w, half_h, nx, ny, tx, ty):
    """곡선 방향에 맞게 기울어진 pill(양끝 둥근 막대) 폴리곤 생성"""
    r = float(half_h)
    half_w = max(float(half_w), r + 1)
    offset = half_w - r
    angles_left  = np.linspace(np.pi / 2, 3 * np.pi / 2, 14)
    angles_right = np.linspace(-np.pi / 2, np.pi / 2, 14)
    pts = []
    for a in angles_left:
        lx = -offset + r * np.cos(a)
        ly = r * np.sin(a)
        pts.append([cx + lx * nx + ly * tx, cy + lx * ny + ly * ty])
    for a in angles_right:
        lx = offset + r * np.cos(a)
        ly = r * np.sin(a)
        pts.append([cx + lx * nx + ly * tx, cy + lx * ny + ly * ty])
    return np.array(pts, dtype=np.float32).reshape((-1, 1, 2)).astype(np.int32)

def draw_bending_line(frame, control_pt):
    h, w = frame.shape[:2]
    center_x = w // 2

    bend = float(np.clip((control_pt[0] - center_x) / max(w * 0.25, 1), -1, 1))

    if bend > 0.06:
        r_ch = 255
        g_ch = int(np.clip(140 - bend * 120, 0, 255))
        b_ch = int(np.clip(30 - bend * 30, 0, 255))
    elif bend < -0.06:
        ab = -bend
        r_ch = int(np.clip(30 - ab * 30, 0, 255))
        g_ch = int(np.clip(180 + ab * 30, 0, 255))
        b_ch = 255
    else:
        r_ch, g_ch, b_ch = 255, 255, 255

    bar_color = (b_ch, g_ch, r_ch)

    p0 = np.array([center_x, 0], dtype=float)
    p2 = np.array([center_x, h], dtype=float)
    p1 = np.array(control_pt, dtype=float)
    t = np.linspace(0, 1, 300).reshape(-1, 1)
    curve = (1 - t)**2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2
    curve_pts = curve.astype(np.int32)

    num_bars = 20
    spine_indices = np.linspace(5, len(curve_pts) - 6, num_bars).astype(int)

    BAR_W_MIN = int(w * 0.07)
    BAR_W_MAX = int(w * 0.16)
    BAR_H     = max(7, h // 48)

    for i, idx in enumerate(spine_indices):
        cx, cy = float(curve_pts[idx][0]), float(curve_pts[idx][1])

        d = 5
        i0 = max(0, idx - d)
        i1 = min(len(curve_pts) - 1, idx + d)
        dx = float(curve_pts[i1][0] - curve_pts[i0][0])
        dy = float(curve_pts[i1][1] - curve_pts[i0][1])
        length = max(np.sqrt(dx**2 + dy**2), 1e-5)
        tx_v, ty_v = dx / length, dy / length
        nx_v, ny_v = -ty_v, tx_v

        norm = i / (num_bars - 1)
        scale = np.sin(norm * np.pi)
        bar_w = int(BAR_W_MIN + scale * (BAR_W_MAX - BAR_W_MIN))

        poly = make_pill_poly(cx, cy, bar_w / 2, BAR_H / 2, nx_v, ny_v, tx_v, ty_v)
        cv2.fillPoly(frame, [poly], bar_color)

# ==========================================
# 4. 메인 실행 루프
# ==========================================
cap = cv2.VideoCapture(0)
start_time = time.time()

prev_right_closed = False
prev_left_closed = False
current_cx, current_cy = 320, 240

with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        if current_cx == 320 and current_cy == 240:
            current_cx, current_cy = w // 2, h // 2

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        right_closed_now = False
        left_closed_now = False
        right_pos, left_pos = None, None
        right_y_norm, left_y_norm = 0.5, 0.5

        if result.hand_landmarks:
            for i, landmarks in enumerate(result.hand_landmarks):
                label = result.handedness[i][0].category_name
                actual_hand = "Right" if label == "Left" else "Left"

                draw_landmarks(frame, landmarks, h, w)

                mcp = landmarks[9]
                px, py = int(mcp.x * w), int(mcp.y * h)
                is_closed = is_hand_closed(landmarks)

                if actual_hand == "Right":
                    if is_closed:
                        right_closed_now = True
                        right_pos = (px, py)
                        right_y_norm = mcp.y
                else:
                    if is_closed:
                        left_closed_now = True
                        left_pos = (px, py)
                        left_y_norm = mcp.y

        # --- 오디오 재생 및 볼륨 로직 ---
        if right_closed_now and not prev_right_closed:
            vol = max(0.1, min(1.0, 1.0 - right_y_norm + 0.2))
            if chu_snd:
                chu_snd.set_volume(vol)
                chu_snd.play()
            cv2.putText(frame, f"Right: CHU! (Vol:{vol:.1f})", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if left_closed_now and not prev_left_closed:
            vol = max(0.1, min(1.0, 1.0 - left_y_norm + 0.2))
            if chuck_snd:
                chuck_snd.set_volume(vol)
                chuck_snd.play()
            cv2.putText(frame, f"Left: CHUCK! (Vol:{vol:.1f})", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # --- 선 휘어짐 로직 ---
        target_cx, target_cy = w // 2, h // 2

        if right_closed_now and left_closed_now:
            target_cx = (right_pos[0] + left_pos[0]) // 2
            target_cy = (right_pos[1] + left_pos[1]) // 2
        elif right_closed_now:
            target_cx, target_cy = right_pos
        elif left_closed_now:
            target_cx, target_cy = left_pos

        current_cx += (target_cx - current_cx) * 0.15
        current_cy += (target_cy - current_cy) * 0.15

        draw_bending_line(frame, (current_cx, current_cy))

        prev_right_closed = right_closed_now
        prev_left_closed = left_closed_now

        cv2.imshow("Hand Interactive", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
pygame.quit()
