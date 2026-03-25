import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import os
import urllib.request
import ssl
import time
import math

try:
    import pygame
    pygame.mixer.init()
    def _load_snd(f): return pygame.mixer.Sound(f) if os.path.exists(f) else None
    domain_snd   = _load_snd("domain.wav")
    aka_snd      = _load_snd("aka.wav")
    ao_snd       = _load_snd("ao.wav")
    murasaki_snd = _load_snd("murasaki.wav")
except Exception:
    domain_snd = aka_snd = ao_snd = murasaki_snd = None

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# ==========================================
# 1. MediaPipe 설정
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

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
    (0,17),(5,9),(9,13),(13,17)
]

# ==========================================
# 2. 제스처 감지 함수
# ==========================================
def is_hand_open(landmarks):
    """4손가락 이상 펼쳐진 상태"""
    wrist = landmarks[0]
    extended = 0
    for tip_idx, pip_idx in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        tip, pip_ = landmarks[tip_idx], landmarks[pip_idx]
        if (tip.x-wrist.x)**2+(tip.y-wrist.y)**2 > (pip_.x-wrist.x)**2+(pip_.y-wrist.y)**2:
            extended += 1
    return extended >= 3

def is_index_only(landmarks):
    """검지만 펼쳐진 상태 (아카)"""
    wrist = landmarks[0]
    tip8, pip6 = landmarks[8], landmarks[6]
    index_ext = ((tip8.x-wrist.x)**2+(tip8.y-wrist.y)**2 >
                 (pip6.x-wrist.x)**2+(pip6.y-wrist.y)**2)
    folded = 0
    for tip_idx, pip_idx in [(12, 10), (16, 14), (20, 18)]:
        tip, pip_ = landmarks[tip_idx], landmarks[pip_idx]
        if (tip.x-wrist.x)**2+(tip.y-wrist.y)**2 < (pip_.x-wrist.x)**2+(pip_.y-wrist.y)**2:
            folded += 1
    return index_ext and folded >= 2

def is_three_pinched(landmarks):
    """엄지·검지·중지 끝이 모여있는 상태 (무라사키)"""
    t, i, m = landmarks[4], landmarks[8], landmarks[12]
    d_ti = math.hypot(t.x-i.x, t.y-i.y)
    d_im = math.hypot(i.x-m.x, i.y-m.y)
    d_tm = math.hypot(t.x-m.x, t.y-m.y)
    return d_ti < 0.07 and d_im < 0.07 and d_tm < 0.09

def hands_close(pos_r, pos_l, w):
    """양손 중심 간 거리가 화면 25% 이하 (아오)"""
    if pos_r is None or pos_l is None:
        return False
    return math.hypot(pos_r[0]-pos_l[0], pos_r[1]-pos_l[1]) < w * 0.25

def is_fingers_crossed(landmarks):
    """검지(8)와 중지(12)가 교차된 상태 (영역전개)"""
    wrist = landmarks[0]
    # 두 손가락 모두 펼쳐져 있어야 함
    for tip_idx, pip_idx in [(8, 6), (12, 10)]:
        tip, pip_ = landmarks[tip_idx], landmarks[pip_idx]
        if (tip.x-wrist.x)**2+(tip.y-wrist.y)**2 < (pip_.x-wrist.x)**2+(pip_.y-wrist.y)**2:
            return False
    # 기저부(MCP) x 순서 vs 끝부분(tip) x 순서가 반대면 교차
    base_idx_left = landmarks[5].x < landmarks[9].x   # 검지 MCP vs 중지 MCP
    tip_idx_left  = landmarks[8].x < landmarks[12].x  # 검지 tip vs 중지 tip
    return base_idx_left != tip_idx_left

# ==========================================
# 3. 공통 유틸
# ==========================================
def draw_landmarks(frame, landmarks, h, w, color=(180, 100, 255)):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255, 255, 255), -1)

def put_text_pil(frame, text, x, y, font_size=48, color=(200, 100, 255)):
    """PIL로 한글/한자 텍스트 렌더링 (없으면 ASCII fallback)"""
    if not PIL_AVAILABLE:
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_size / 40, color[::-1], 2)
        return
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = None
    for font_path in [
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
        "/System/Library/Fonts/AppleGothic.ttf",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    ]:
        try:
            font = ImageFont.truetype(font_path, font_size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    draw.text((x, y), text, font=font, fill=color)
    frame[:] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def add_vignette(frame, color_bgr, strength=0.5):
    """화면 가장자리에 색조 vignette 추가"""
    h, w = frame.shape[:2]
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt(((X - w/2)/(w/2))**2 + ((Y - h/2)/(h/2))**2)
    mask = np.clip((dist - 0.5) * 2.5, 0, 1).astype(np.float32)
    vignette = np.zeros_like(frame, dtype=np.float32)
    vignette[:] = color_bgr
    frame[:] = np.clip(
        frame.astype(np.float32) * (1 - mask[..., None] * strength) +
        vignette * mask[..., None] * strength, 0, 255
    ).astype(np.uint8)

# ==========================================
# 3.5. 손끝 임팩트 효과
# ==========================================
FINGERTIP_INDICES = [4, 8, 12, 16, 20]  # 엄지~소지 끝

def _tip_pos(lm, idx, h, w):
    return (int(lm[idx].x * w), int(lm[idx].y * h))

def _glow_burst(frame, positions, inner_color, outer_color, inner_r, outer_r):
    """여러 위치에 글로우를 한 번에 배치 적용 (addWeighted 1회)"""
    glow = np.zeros_like(frame)
    for pos in positions:
        cv2.circle(glow, pos, max(1, outer_r), outer_color, -1)
    frame[:] = cv2.addWeighted(frame, 0.58, glow, 0.42, 0)
    for pos in positions:
        cv2.circle(frame, pos, max(1, inner_r), inner_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, pos, max(2, inner_r // 3), (255, 255, 255), -1, lineType=cv2.LINE_AA)

def tip_impact_aka(frame, lm, h, w, t):
    """아카: 검지 끝에서 붉은 폭발 에너지"""
    pos = _tip_pos(lm, 8, h, w)
    pulse = abs(math.sin(t * 12))

    _glow_burst(frame, [pos],
                inner_color=(0, 60, 255),
                outer_color=(0, 15, 130),
                inner_r=int(14 + 10 * pulse),
                outer_r=int(38 + 16 * pulse))

    # 방사 스파크 12방향
    for i in range(12):
        angle = 2 * math.pi * i / 12 + t * 5
        vary  = 0.5 + 0.5 * abs(math.sin(t * 8 + i * 0.9))
        spark = int((20 + 24 * pulse) * vary)
        ex = pos[0] + int(math.cos(angle) * spark)
        ey = pos[1] + int(math.sin(angle) * spark)
        brightness = int(140 + 115 * pulse)
        cv2.line(frame, pos, (ex, ey),
                 (0, brightness // 3, brightness), 2, lineType=cv2.LINE_AA)

    # 크랙 링 2겹
    cv2.circle(frame, pos, int(30 + 18 * pulse), (0, 40, 200), 1, lineType=cv2.LINE_AA)
    cv2.circle(frame, pos, int(46 + 12 * pulse), (0, 20, 110), 1, lineType=cv2.LINE_AA)

def tip_impact_ao(frame, lm, h, w, t):
    """아오: 모든 손끝에서 파란 흡인 에너지"""
    positions = [_tip_pos(lm, idx, h, w) for idx in FINGERTIP_INDICES]

    _glow_burst(frame, positions,
                inner_color=(255, 160, 0),
                outer_color=(110, 55, 0),
                inner_r=11, outer_r=30)

    for i, pos in enumerate(positions):
        phase = i * 0.6
        pulse = abs(math.sin(t * 7 + phase))
        # 안쪽으로 수렴하는 링 3겹
        for ri in range(3):
            t_ring = (t * 1.8 + ri * 0.33 + phase) % 1.0
            r = int((1.0 - t_ring) * 34 + 4)
            a_val = int(220 * (1 - t_ring))
            cv2.circle(frame, pos, r,
                       (a_val, int(a_val * 0.45), 0), 1, lineType=cv2.LINE_AA)
        cv2.circle(frame, pos, int(6 + 4 * pulse),
                   (255, 210, 60), -1, lineType=cv2.LINE_AA)

def tip_impact_murasaki(frame, lm, h, w, t):
    """무라사키: 엄지·검지·중지에서 보라 에너지 + 삼각 아크"""
    positions = [_tip_pos(lm, idx, h, w) for idx in [4, 8, 12]]
    pulse_r = int(12 + 8 * abs(math.sin(t * 10)))

    _glow_burst(frame, positions,
                inner_color=(180, 0, 255),
                outer_color=(75, 0, 130),
                inner_r=pulse_r, outer_r=34)

    # 세 손끝 사이 지글거리는 아크
    for j in range(3):
        p1, p2 = positions[j], positions[(j + 1) % 3]
        mid_x = (p1[0] + p2[0]) // 2 + int(7 * math.sin(t * 15 + j))
        mid_y = (p1[1] + p2[1]) // 2 + int(7 * math.cos(t * 12 + j))
        cv2.line(frame, p1, (mid_x, mid_y), (210, 0, 255), 2, lineType=cv2.LINE_AA)
        cv2.line(frame, (mid_x, mid_y), p2,  (210, 0, 255), 2, lineType=cv2.LINE_AA)

    # 개별 스파크
    for i, pos in enumerate(positions):
        phase = i * 2.1
        pulse = abs(math.sin(t * 10 + phase))
        for k in range(6):
            angle = 2 * math.pi * k / 6 + t * 6 + phase
            spark = int(8 + 13 * pulse)
            ex = pos[0] + int(math.cos(angle) * spark)
            ey = pos[1] + int(math.sin(angle) * spark)
            cv2.line(frame, pos, (ex, ey),
                     (int(160 * pulse), 0, 255), 1, lineType=cv2.LINE_AA)

def tip_impact_domain(frame, lm, h, w, t):
    """영역전개: 모든 손끝에서 보라 에너지 점"""
    positions = [_tip_pos(lm, idx, h, w) for idx in FINGERTIP_INDICES]

    _glow_burst(frame, positions,
                inner_color=(140, 0, 220),
                outer_color=(55, 0, 95),
                inner_r=9, outer_r=25)

    for i, pos in enumerate(positions):
        phase = i * 0.8
        pulse = abs(math.sin(t * 4 + phase))
        # 천천히 회전하는 에너지 도트
        for k in range(4):
            angle = 2 * math.pi * k / 4 + t * 1.5 + phase
            r_off = int(14 + 8 * pulse)
            dot = (pos[0] + int(math.cos(angle) * r_off),
                   pos[1] + int(math.sin(angle) * r_off))
            cv2.circle(frame, dot, 3, (185, 55, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, pos, int(6 + 3 * pulse),
                   (180, 80, 255), -1, lineType=cv2.LINE_AA)

# ==========================================
# 4. 아카 (赫) - 척술 반전 「赤」
# ==========================================
class AkaEffect:
    DURATION = 2.5
    COOLDOWN = 2.5

    def __init__(self):
        self.active = False
        self.start_time = 0
        self.last_end = 0
        self.origin = (320, 240)

    def can_trigger(self):
        return not self.active and time.time() - self.last_end > self.COOLDOWN

    def trigger(self, origin):
        if not self.can_trigger():
            return
        self.active = True
        self.start_time = time.time()
        self.origin = origin
        if aka_snd:
            aka_snd.play()

    def update(self):
        if self.active and time.time() - self.start_time > self.DURATION:
            self.active = False
            self.last_end = time.time()

    def draw(self, frame):
        if not self.active:
            return frame
        h, w = frame.shape[:2]
        t = time.time() - self.start_time
        progress = t / self.DURATION
        ox, oy = self.origin

        overlay = frame.copy()

        # 적색 vignette
        add_vignette(overlay, (0, 30, 220), strength=min(0.6, progress * 2))

        # 팽창하는 충격파 링 (빨강)
        max_r = int(math.hypot(w, h))
        for i in range(4):
            t_wave = (progress * 1.2 + i * 0.22) % 1.0
            r = int(t_wave * max_r)
            thickness = max(1, int(10 * (1 - t_wave)))
            red_val = int(np.clip(255 * (1 - t_wave * 0.5), 100, 255))
            cv2.circle(overlay, (ox, oy), r,
                       (0, int(red_val * 0.2), red_val), thickness, lineType=cv2.LINE_AA)

        # 방사형 척력 선 (origin 기준)
        num_rays = 20
        for i in range(num_rays):
            angle = 2 * math.pi * i / num_rays
            ray_fade = max(0.0, 1.0 - progress * 1.3)
            ray_len = int(min(w, h) * 0.55 * ray_fade + min(w, h) * 0.05)
            ex = ox + int(math.cos(angle) * ray_len)
            ey = oy + int(math.sin(angle) * ray_len)
            intensity = int(200 * ray_fade)
            cv2.line(overlay, (ox, oy), (ex, ey),
                     (0, intensity // 4, intensity), 2, lineType=cv2.LINE_AA)

        # 중심 섬광
        if t < 0.4:
            glow_r = int(60 * (1 - t / 0.4))
            cv2.circle(overlay, (ox, oy), glow_r, (0, 100, 255), -1)

        # 텍스트
        if progress < 0.8:
            put_text_pil(overlay, "赫", ox - 40, oy - 100,
                         font_size=80, color=(255, 80, 80))
            put_text_pil(overlay, "술식반전「赤」", ox - 100, oy - 30,
                         font_size=28, color=(255, 160, 160))

        return overlay

# ==========================================
# 5. 아오 (蒼) - 술식순전 「蒼」
# ==========================================
class AoEffect:
    DURATION = 2.5
    COOLDOWN = 2.5

    def __init__(self):
        self.active = False
        self.start_time = 0
        self.last_end = 0
        self.origin = (320, 240)

    def can_trigger(self):
        return not self.active and time.time() - self.last_end > self.COOLDOWN

    def trigger(self, origin):
        if not self.can_trigger():
            return
        self.active = True
        self.start_time = time.time()
        self.origin = origin
        if ao_snd:
            ao_snd.play()

    def update(self):
        if self.active and time.time() - self.start_time > self.DURATION:
            self.active = False
            self.last_end = time.time()

    def draw(self, frame):
        if not self.active:
            return frame
        h, w = frame.shape[:2]
        t_elapsed = time.time() - self.start_time
        t_global = time.time()
        progress = t_elapsed / self.DURATION
        ox, oy = self.origin

        overlay = frame.copy()

        # 청색 vignette
        add_vignette(overlay, (180, 60, 0), strength=min(0.6, progress * 2))

        # 수렴하는 나선 선 (안으로 빨려드는 느낌)
        num_spirals = 24
        max_reach = int(math.hypot(w, h) * 0.6)
        for i in range(num_spirals):
            base_angle = 2 * math.pi * i / num_spirals + t_global * 1.5
            # 시작점: 바깥쪽 → origin 방향으로 수렴
            reach = max_reach * (1.0 - progress * 0.6)
            sx = ox + int(math.cos(base_angle) * reach)
            sy = oy + int(math.sin(base_angle) * reach)
            # 끝점: origin 근처
            inner_r = int(30 + 20 * math.sin(t_global * 3 + i))
            ex = ox + int(math.cos(base_angle + math.pi * 0.15) * inner_r)
            ey = oy + int(math.sin(base_angle + math.pi * 0.15) * inner_r)
            fade = max(0.0, 1.0 - progress * 1.2)
            intensity = int(180 * fade)
            cv2.line(overlay, (sx, sy), (ex, ey),
                     (intensity, intensity // 4, 0), 2, lineType=cv2.LINE_AA)

        # 수축하는 동심원
        for i in range(3):
            t_ring = (progress * 1.5 + i * 0.3) % 1.0
            r = int(max_reach * (1.0 - t_ring) * 0.7)
            if r > 5:
                thickness = max(1, int(8 * (1 - t_ring)))
                blue_val = int(np.clip(200 + 55 * t_ring, 0, 255))
                cv2.circle(overlay, (ox, oy), r,
                           (blue_val, 80, 0), thickness, lineType=cv2.LINE_AA)

        # 중심 흡수 코어
        core_r = int(20 + 15 * abs(math.sin(t_global * 4)))
        cv2.circle(overlay, (ox, oy), core_r, (255, 200, 50), -1)
        cv2.circle(overlay, (ox, oy), core_r + 3, (255, 255, 255), 2)

        # 텍스트
        if progress < 0.8:
            put_text_pil(overlay, "蒼", ox - 40, oy - 100,
                         font_size=80, color=(80, 200, 255))
            put_text_pil(overlay, "술식순전「蒼」", ox - 100, oy - 30,
                         font_size=28, color=(150, 220, 255))

        return overlay

# ==========================================
# 6. 무라사키 (虚式 茈) - 허식·자
# ==========================================
class MurasakiEffect:
    DURATION = 4.0
    COOLDOWN = 3.5

    def __init__(self):
        self.active = False
        self.start_time = 0
        self.last_end = 0
        self.origin = (320, 240)

    def can_trigger(self):
        return not self.active and time.time() - self.last_end > self.COOLDOWN

    def trigger(self, origin):
        if not self.can_trigger():
            return
        self.active = True
        self.start_time = time.time()
        self.origin = origin
        if murasaki_snd:
            murasaki_snd.play()

    def update(self):
        if self.active and time.time() - self.start_time > self.DURATION:
            self.active = False
            self.last_end = time.time()

    def draw(self, frame):
        if not self.active:
            return frame
        h, w = frame.shape[:2]
        t_elapsed = time.time() - self.start_time
        t_global = time.time()
        progress = t_elapsed / self.DURATION
        ox, oy = self.origin

        overlay = frame.copy()

        # ── Phase A (0~0.3): 적·청 에너지 수렴 ──
        if progress < 0.3:
            p = progress / 0.3
            # 적색 우측에서 수렴
            for i in range(12):
                angle = 2 * math.pi * i / 12 + t_global * 2
                reach = int(min(w, h) * 0.4 * (1 - p))
                sx = ox + int(math.cos(angle) * reach)
                sy = oy + int(math.sin(angle) * reach)
                cv2.line(overlay, (sx, sy), (ox, oy),
                         (0, 0, 200), 2, lineType=cv2.LINE_AA)
                cv2.line(overlay, (sx, sy), (ox, oy),
                         (200, 0, 0), 1, lineType=cv2.LINE_AA)
            orb_r = int(10 + 30 * p)
            cv2.circle(overlay, (ox, oy), orb_r, (120, 0, 220), -1)

        # ── Phase B (0.3~0.6): 오브 형성·진동 ──
        elif progress < 0.6:
            p = (progress - 0.3) / 0.3
            orb_r = int(35 + 8 * math.sin(t_global * 15))  # 진동
            # 내부: 적+청 혼합
            cv2.circle(overlay, (ox, oy), orb_r, (180, 0, 255), -1)
            cv2.circle(overlay, (ox, oy), orb_r - 8, (80, 0, 200), -1)
            cv2.circle(overlay, (ox, oy), orb_r, (255, 255, 255), 2)
            # 크랙 라인
            for i in range(8):
                angle = 2 * math.pi * i / 8 + p * math.pi
                crack_len = int(orb_r * 0.8)
                ex = ox + int(math.cos(angle) * (orb_r + crack_len))
                ey = oy + int(math.sin(angle) * (orb_r + crack_len))
                cv2.line(overlay, (ox, oy), (ex, ey),
                         (150, 0, 255), 1, lineType=cv2.LINE_AA)
            add_vignette(overlay, (100, 0, 180), strength=0.35)

        # ── Phase C (0.6~0.85): 발사·폭발 ──
        elif progress < 0.85:
            p = (progress - 0.6) / 0.25
            max_r = int(math.hypot(w, h))

            # 보라색 충격파 (hollow purple 핵심)
            for i in range(5):
                t_wave = (p + i * 0.18) % 1.0
                r = int(t_wave * max_r * 1.15)
                thickness = max(1, int(14 * (1 - t_wave)))
                r_ch = int(np.clip(200 * (1 - t_wave * 0.4), 0, 255))
                b_ch = int(np.clip(200 + 55 * t_wave, 0, 255))
                cv2.circle(overlay, (ox, oy), r,
                           (b_ch, 0, r_ch), thickness, lineType=cv2.LINE_AA)

            # 섬광
            if p < 0.3:
                flash = (0.3 - p) / 0.3
                white = np.full_like(frame, 255)
                overlay = cv2.addWeighted(overlay, 1 - flash * 0.85, white, flash * 0.85, 0)

            add_vignette(overlay, (160, 0, 255), strength=0.5 * (1 - p))

        # ── Phase D (0.85~1.0): 잔상 페이드 ──
        else:
            p = (progress - 0.85) / 0.15
            add_vignette(overlay, (80, 0, 130), strength=max(0, 0.3 * (1 - p)))

        # 텍스트
        if 0.05 < progress < 0.9:
            txt_alpha_end = min(1.0, (0.9 - progress) / 0.2)
            txt_alpha_start = min(1.0, progress / 0.1)
            alpha = txt_alpha_start * txt_alpha_end
            if alpha > 0.1:
                put_text_pil(overlay, "虚式 茈", ox - 100, oy - 110,
                             font_size=72, color=(220, 100, 255))
                put_text_pil(overlay, "허식·자 (Hollow Purple)", ox - 140, oy - 30,
                             font_size=26, color=(200, 140, 255))

        return overlay

# ==========================================
# 7. 영역전개 (無量空處)
# ==========================================
class DomainExpansion:
    PHASE_EXPAND   = 1
    PHASE_HOLD     = 2
    PHASE_COLLAPSE = 3
    DURATION = {1: 1.5, 2: 5.0, 3: 1.2}

    def __init__(self):
        self.active = False
        self.phase = 0
        self.phase_start = 0
        self.tiles = []

    def _spawn_tiles(self, w, h):
        rng = np.random.default_rng(42)
        self.tiles = []
        for _ in range(60):
            tx = int(rng.integers(0, w))
            ty = int(rng.integers(0, h))
            tw = int(rng.integers(30, 120))
            th = int(rng.integers(20, 80))
            speed = rng.uniform(0.2, 1.0)
            self.tiles.append([tx, ty, tw, th, speed])

    def can_trigger(self):
        return not self.active

    def trigger(self):
        if not self.can_trigger():
            return
        self.active = True
        self.phase = self.PHASE_EXPAND
        self.phase_start = time.time()
        if domain_snd:
            domain_snd.play()

    def update(self):
        if not self.active:
            return
        elapsed = time.time() - self.phase_start
        if elapsed >= self.DURATION[self.phase]:
            if self.phase == self.PHASE_EXPAND:
                self.phase = self.PHASE_HOLD
                self.phase_start = time.time()
            elif self.phase == self.PHASE_HOLD:
                self.phase = self.PHASE_COLLAPSE
                self.phase_start = time.time()
            elif self.phase == self.PHASE_COLLAPSE:
                self.active = False
                self.phase = 0
                self.tiles = []

    def draw(self, frame):
        if not self.active:
            return frame
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        elapsed = time.time() - self.phase_start
        t_global = time.time()

        if not self.tiles:
            self._spawn_tiles(w, h)

        if self.phase == self.PHASE_EXPAND:
            progress = elapsed / self.DURATION[self.PHASE_EXPAND]
            dark = np.zeros_like(frame)
            overlay = cv2.addWeighted(frame, max(0.05, 1 - progress * 0.95), dark, progress * 0.95, 0)
            max_r = int(math.hypot(w, h))
            for i in range(3):
                t_wave = (progress + i * 0.28) % 1.0
                r = int(t_wave * max_r * 1.1)
                thickness = max(1, int(12 * (1 - t_wave)))
                blue  = int(np.clip(80 + 175 * t_wave, 0, 255))
                red   = int(np.clip(180 * (1 - t_wave), 0, 255))
                cv2.circle(overlay, (cx, cy), r, (blue, 0, red), thickness, lineType=cv2.LINE_AA)
            glow_r = max(5, int(80 * (1 - progress)))
            glow_layer = overlay.copy()
            cv2.circle(glow_layer, (cx, cy), glow_r, (255, 220, 255), -1)
            overlay = cv2.addWeighted(overlay, 0.7, glow_layer, 0.3, 0)
            if progress < 0.4:
                fa = (0.4 - progress) / 0.4
                for i in range(16):
                    angle = 2 * math.pi * i / 16
                    ray_len = int(min(w, h) * 0.5 * fa)
                    ex = cx + int(math.cos(angle) * ray_len)
                    ey = cy + int(math.sin(angle) * ray_len)
                    cv2.line(overlay, (cx, cy), (ex, ey),
                             (int(200*fa), 0, int(200*fa)*2), 2, lineType=cv2.LINE_AA)
            return overlay

        elif self.phase == self.PHASE_HOLD:
            dark = np.zeros_like(frame)
            overlay = cv2.addWeighted(frame, 0.12, dark, 0.88, 0)
            for tile in self.tiles:
                tx, ty, tw, th, speed = tile
                anim_y = int(ty + math.sin(t_global * speed + tx * 0.01) * 15)
                anim_x = int(tx + math.cos(t_global * speed * 0.7 + ty * 0.01) * 10)
                dist = math.hypot(anim_x - cx, anim_y - cy)
                max_dist = math.hypot(cx, cy)
                alpha_tile = max(0.0, 1.0 - dist / max_dist)
                pulse = 0.4 + 0.6 * abs(math.sin(t_global * speed * 0.8 + tx * 0.05))
                tile_alpha = alpha_tile * pulse
                if tile_alpha < 0.05:
                    continue
                x1 = max(0, anim_x); y1 = max(0, anim_y)
                x2 = min(w-1, anim_x+tw); y2 = min(h-1, anim_y+th)
                if x2 <= x1 or y2 <= y1:
                    continue
                c_val = int(40 + 80 * tile_alpha)
                tile_layer = overlay.copy()
                cv2.rectangle(tile_layer, (x1, y1), (x2, y2), (c_val*2, 0, c_val*3), 1)
                cv2.rectangle(tile_layer, (x1+1, y1+1), (x2-1, y2-1),
                              (c_val//4, 0, c_val//2), -1)
                overlay = cv2.addWeighted(overlay, 1.0 - tile_alpha*0.4,
                                          tile_layer, tile_alpha*0.4, 0)
            for i in range(24):
                angle = (2*math.pi*i/24) + t_global*0.25
                pulse = 0.4 + 0.6 * abs(math.sin(t_global*1.5 + i*0.4))
                r_line = int(pulse * min(w, h) * 0.55)
                ex = cx + int(math.cos(angle) * r_line)
                ey = cy + int(math.sin(angle) * r_line)
                intensity = int(60 + 100 * pulse)
                cv2.line(overlay, (cx, cy), (ex, ey),
                         (intensity, 0, intensity*2), 1, lineType=cv2.LINE_AA)
            boundary_r = int(min(w, h) * 0.48)
            ring_pulse = int(3 + 2 * math.sin(t_global * 3))
            cv2.circle(overlay, (cx, cy), boundary_r,
                       (120, 0, 220), ring_pulse, lineType=cv2.LINE_AA)
            hole_r = int(50 + 8 * math.sin(t_global * 2))
            cv2.circle(overlay, (cx, cy), hole_r, (0, 0, 0), -1)
            cv2.circle(overlay, (cx, cy), hole_r+4, (160, 0, 255), 2, lineType=cv2.LINE_AA)
            text_y = cy + int(h * 0.32)
            put_text_pil(overlay, "無量空處", cx-120, text_y-60,
                         font_size=64, color=(220, 130, 255))
            put_text_pil(overlay, "영역전개", cx-60, text_y+10,
                         font_size=36, color=(180, 80, 220))
            return overlay

        elif self.phase == self.PHASE_COLLAPSE:
            progress = elapsed / self.DURATION[self.PHASE_COLLAPSE]
            dark = np.zeros_like(frame)
            void_alpha = max(0.0, 0.88 * (1 - progress))
            overlay = cv2.addWeighted(frame, 1-void_alpha, dark, void_alpha, 0)
            max_r = int(math.hypot(w, h))
            for i in range(2):
                t_ring = max(0.0, 1.0 - progress - i*0.15)
                r = int(t_ring * max_r * 0.55)
                if r > 0:
                    intensity = int(200 * t_ring)
                    cv2.circle(overlay, (cx, cy), r,
                               (intensity, 0, intensity*2),
                               max(1, int(5*t_ring)), lineType=cv2.LINE_AA)
            if progress > 0.8:
                flash = (progress - 0.8) / 0.2
                white = np.full_like(frame, 255)
                overlay = cv2.addWeighted(overlay, 1-flash*0.7, white, flash*0.7, 0)
            return overlay

        return frame

# ==========================================
# 8. 메인 루프
# ==========================================
cap = cv2.VideoCapture(0)
start_time = time.time()

aka      = AkaEffect()
ao       = AoEffect()
murasaki = MurasakiEffect()
domain   = DomainExpansion()

domain_hold_start  = None
DOMAIN_HOLD_TIME   = 1.0   # 영역전개: 양손 멀리 펼침 1초 유지
murasaki_hold_start = None
MURASAKI_HOLD_TIME  = 0.5  # 무라사키: 핀치 0.5초 유지

def any_effect_active():
    return aka.active or ao.active or murasaki.active or domain.active

with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb_frame  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result     = landmarker.detect_for_video(mp_image, timestamp_ms)

        # ── 손 정보 수집 ──────────────────────────────────────
        right_lm = left_lm = None
        right_pos = left_pos = None  # MCP(9번) 기준 중심
        right_pinch_pos = None       # 무라사키용 핀치 중심

        if result.hand_landmarks:
            for i, landmarks in enumerate(result.hand_landmarks):
                label = result.handedness[i][0].category_name
                actual = "Right" if label == "Left" else "Left"

                lm_color = (0, 200, 255) if actual == "Right" else (255, 200, 0)
                draw_landmarks(frame, landmarks, h, w, color=lm_color)

                mcp = landmarks[9]
                pos = (int(mcp.x * w), int(mcp.y * h))

                if actual == "Right":
                    right_lm  = landmarks
                    right_pos = pos
                else:
                    left_lm  = landmarks
                    left_pos = pos

        # ── 제스처 판정 ───────────────────────────────────────
        right_open    = is_hand_open(right_lm) if right_lm else False
        left_open     = is_hand_open(left_lm)  if left_lm  else False
        right_index   = is_index_only(right_lm) if right_lm else False
        right_pinched = is_three_pinched(right_lm) if right_lm else False
        left_pinched  = is_three_pinched(left_lm)  if left_lm  else False

        both_open   = right_open and left_open
        ao_gesture  = both_open and hands_close(right_pos, left_pos, w)
        de_gesture  = (is_fingers_crossed(right_lm) if right_lm else False) or \
                      (is_fingers_crossed(left_lm)  if left_lm  else False)

        # 무라사키 핀치 위치 (검지 끝 기준)
        if right_pinched and right_lm:
            idx8 = right_lm[8]
            right_pinch_pos = (int(idx8.x * w), int(idx8.y * h))
        elif left_pinched and left_lm:
            idx8 = left_lm[8]
            right_pinch_pos = (int(idx8.x * w), int(idx8.y * h))

        # ── 효과 트리거 (우선순위: 무라사키 > 아오 > 아카 > 영역전개) ──
        if not any_effect_active():

            # 무라사키: 핀치 0.5초 유지
            if right_pinch_pos:
                if murasaki_hold_start is None:
                    murasaki_hold_start = time.time()
                elif time.time() - murasaki_hold_start >= MURASAKI_HOLD_TIME:
                    murasaki.trigger(right_pinch_pos)
                    murasaki_hold_start = None
                else:
                    # 충전 표시
                    ratio = (time.time() - murasaki_hold_start) / MURASAKI_HOLD_TIME
                    bx = right_pinch_pos[0] - 40
                    by = right_pinch_pos[1] - 30
                    cv2.rectangle(frame, (bx, by), (bx+80, by+10), (40, 0, 60), -1)
                    cv2.rectangle(frame, (bx, by), (bx+int(80*ratio), by+10), (180, 0, 255), -1)
            else:
                murasaki_hold_start = None

            # 아오: 양손 붙여 펼치기 (즉시)
            if not murasaki.active and ao_gesture and ao.can_trigger():
                mid = ((right_pos[0]+left_pos[0])//2, (right_pos[1]+left_pos[1])//2)
                ao.trigger(mid)
                domain_hold_start = None

            # 아카: 오른손 검지만 (즉시)
            elif not ao.active and right_index and right_pos and aka.can_trigger():
                aka.trigger(right_pos)

            # 영역전개: 양손 멀리 펼침 1초 유지
            elif not aka.active and not ao.active and de_gesture:
                if domain_hold_start is None:
                    domain_hold_start = time.time()
                hold_elapsed = time.time() - domain_hold_start
                if hold_elapsed >= DOMAIN_HOLD_TIME:
                    domain.trigger()
                    domain_hold_start = None
                else:
                    ratio = hold_elapsed / DOMAIN_HOLD_TIME
                    bar_total = int(w * 0.5)
                    bar_x = (w - bar_total) // 2
                    bar_y = h - 55
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_total, bar_y+18), (50, 0, 80), -1)
                    cv2.rectangle(frame, (bar_x, bar_y),
                                  (bar_x+int(bar_total*ratio), bar_y+18), (180, 0, 255), -1)
                    put_text_pil(frame, "영역전개 충전 중...", bar_x, bar_y-38,
                                 font_size=26, color=(210, 130, 255))
            else:
                if not de_gesture:
                    domain_hold_start = None
        else:
            murasaki_hold_start = None
            domain_hold_start   = None

        # ── 업데이트 & 렌더링 ─────────────────────────────────
        aka.update();      frame = aka.draw(frame)
        ao.update();       frame = ao.draw(frame)
        murasaki.update(); frame = murasaki.draw(frame)
        domain.update();   frame = domain.draw(frame)

        # ── 손끝 임팩트 (효과 오버레이 위에 렌더링) ──────────
        t_now = time.time()
        if aka.active and right_lm:
            tip_impact_aka(frame, right_lm, h, w, t_now)
        if ao.active:
            if right_lm: tip_impact_ao(frame, right_lm, h, w, t_now)
            if left_lm:  tip_impact_ao(frame, left_lm,  h, w, t_now)
        if murasaki.active:
            m_lm = (right_lm if (right_lm and is_three_pinched(right_lm)) else left_lm)
            if m_lm: tip_impact_murasaki(frame, m_lm, h, w, t_now)
        if domain.active and domain.phase == domain.PHASE_HOLD:
            if right_lm: tip_impact_domain(frame, right_lm, h, w, t_now)
            if left_lm:  tip_impact_domain(frame, left_lm,  h, w, t_now)

        # 안내 텍스트 (효과 비활성시)
        if not any_effect_active():
            guides = [
                "R index only       -> 赫 (아카)",
                "Both open + close  -> 蒼 (아오)",
                "3-finger pinch 0.5s -> 虚式茈 (무라사키)",
                "Cross index+middle 1s -> 영역전개",
            ]
            for gi, g in enumerate(guides):
                cv2.putText(frame, g, (10, 22 + gi*20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

        cv2.imshow("고조 사토루 - 주술회전", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
try:
    import pygame
    pygame.quit()
except Exception:
    pass
