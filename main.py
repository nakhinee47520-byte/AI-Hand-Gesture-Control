import cv2
import mediapipe as mp
import math
import numpy as np
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

CONVERGE_THRESHOLD = 0.15   # threshold จีบ 4 นิ้วรวมกัน (toggle ON/OFF)
PINCH_THRESHOLD = 0.6       # threshold จีบทีละมือ (เปลี่ยนฟิลเตอร์)
FILTER_COOLDOWN = 0.8  # วินาที
Z_THRESHOLD = 0.05          # ระยะขยับลึก/ตื้นที่ต้องดัน/ดึงถึงจะ trigger

FILTER_NAMES = [
    "B&W Scan",
    "Cyberpunk",
    "VHS Glitch",
    "Thermal",
    "X-Ray",
    "Halftone Vision",
    "Cartoon",
    "Negative"
]

current_filter = 0

filter_transition = 0
TRANSITION_DURATION = 0.2

is_activated = False
was_converged = False

# เก็บ state ของมือแต่ละข้างแยกกัน สำหรับตรวจจับดัน/ดึง
hand_state = {
    "Right": {
        "was_pinching": False,
        "start_z": None,
        "last_trigger": 0
    },

    "Left": {
        "was_pinching": False,
        "start_z": None,
        "last_trigger": 0
    },
}


def count_fingers(hand, hand_label):
    fingers = []
    if hand_label == "Right":
        if hand.landmark[4].x < hand.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if hand.landmark[4].x > hand.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)

    tips = [8, 12, 16, 20]
    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip-2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1)


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def sort_corners_clockwise(points):
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)

    def angle(p):
        return math.atan2(p[1] - cy, p[0] - cx)

    return sorted(points, key=angle)


def is_single_hand_pinching(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    wrist = hand_landmarks.landmark[0]
    middle_mcp = hand_landmarks.landmark[9]

    pinch_dist = distance((thumb_tip.x, thumb_tip.y), (index_tip.x, index_tip.y))
    hand_size = distance((wrist.x, wrist.y), (middle_mcp.x, middle_mcp.y))

    if hand_size == 0:
        return False

    return (pinch_dist / hand_size) < PINCH_THRESHOLD


def get_pinch_z(hand_landmarks):
    # ใช้ z เฉลี่ยของโป้ง+ชี้ เป็นตัวแทนความลึกของจุดจีบ
    return (hand_landmarks.landmark[4].z + hand_landmarks.landmark[8].z) / 2

def trigger_transition():
    global filter_transition
    filter_transition = time.time()

def apply_filter(img, sorted_points, filter_idx):
    h, w, _ = img.shape

    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(sorted_points, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)

    if filter_idx == 0:
        # B&W Scan
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        for y in range(0, h, 5):
            processed[y:y+1] = processed[y:y+1] * 0.5


    elif filter_idx == 1:
        # Cyberpunk
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        hsv[:,:,0] = (hsv[:,:,0] + 130) % 180
        hsv[:,:,1] = np.clip(hsv[:,:,1]*1.8,0,255)

        processed = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


    elif filter_idx == 2:
        # VHS Glitch
        processed = img.copy()

        shift = 8

        processed[:,:,0] = np.roll(
            processed[:,:,0], shift, axis=1
        )

        noise = np.random.randint(
            0,40,img.shape,
            dtype=np.uint8
        )

        processed = cv2.add(
            processed,
            noise
        )


    elif filter_idx == 3:
        # Thermal
        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        processed = cv2.applyColorMap(
            gray,
            cv2.COLORMAP_JET
        )


    elif filter_idx == 4:
        # X-Ray

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        # เพิ่ม contrast
        gray = cv2.equalizeHist(gray)

        # ทำให้เหมือนภาพ X-Ray
        xray = cv2.cvtColor(
            gray,
            cv2.COLOR_GRAY2BGR
        )

        xray[:,:,0] = gray * 0.6
        xray[:,:,1] = gray * 0.9
        xray[:,:,2] = gray

        processed = np.clip(
            xray,
            0,
            255
        ).astype(np.uint8)


    elif filter_idx == 5:
        # Halftone Visionละเอียด

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        spacing = 3   # ระยะห่างจุด (ลด = ละเอียดขึ้น)

        processed = np.zeros_like(img)

        for y in range(0, h, spacing):
            for x in range(0, w, spacing):

                brightness = gray[y, x]

                # จุดเล็กตามความสว่าง
                radius = int(
                    (brightness / 255) * 2.5
                )

                if radius > 0:
                    cv2.circle(
                        processed,
                        (x, y),
                        radius,
                        (255,80,30),
                        -1
                    )

        # เพิ่มพื้นหลังดำ
        processed = cv2.addWeighted(
            processed,
            1,
            np.zeros_like(processed),
            0,
            0
        )


    elif filter_idx == 6:
        # Cartoon

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        blur = cv2.medianBlur(
            gray,
            7
        )

        edges = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            9,
            9
        )

        color = cv2.bilateralFilter(
            img,
            9,
            250,
            250
        )

        processed = cv2.bitwise_and(
            color,
            color,
            mask=edges
        )


    else:
        # Negative
        processed = cv2.bitwise_not(img)

    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    result = np.where(mask_3ch == 255, processed, img)

    return result


while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_img)

    h, w, _ = img.shape

    converged_now = False
    frame_points_px = []

    # เก็บ label ที่เจอในเฟรมนี้ ไว้เช็คว่ามือไหนหายไปบ้าง (ต้อง reset state)
    seen_labels = set()

    if results.multi_hand_landmarks:
        tip_points_norm = []
        hand_sizes = []

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            hand_label = results.multi_handedness[idx].classification[0].label
            seen_labels.add(hand_label)

            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]
            wrist = hand_landmarks.landmark[0]
            middle_mcp = hand_landmarks.landmark[9]

            tip_points_norm.append((thumb_tip.x, thumb_tip.y))
            tip_points_norm.append((index_tip.x, index_tip.y))
            frame_points_px.append((int(thumb_tip.x * w), int(thumb_tip.y * h)))
            frame_points_px.append((int(index_tip.x * w), int(index_tip.y * h)))

            hand_size = distance((wrist.x, wrist.y), (middle_mcp.x, middle_mcp.y))
            hand_sizes.append(hand_size)

            # --- เช็คจีบทีละมือ + ขยับลึก/ตื้น (เฉพาะตอนกรอบ ON แล้ว) ---
            if is_activated and hand_label in ("Right", "Left"):
                state = hand_state[hand_label]
                pinching = is_single_hand_pinching(hand_landmarks)

                if pinching and not state["was_pinching"]:
                    # เพิ่งเริ่มจีบ -> บันทึก z ตั้งต้น
                    state["start_z"] = get_pinch_z(hand_landmarks)
                    state["triggered"] = False

                elif pinching and state["was_pinching"]:
                    current_z = get_pinch_z(hand_landmarks)
                    delta_z = current_z - state["start_z"]

                    now = time.time()

                    if now - state["last_trigger"] > FILTER_COOLDOWN:

                        if hand_label == "Right" and delta_z < -Z_THRESHOLD:

                            current_filter = (
                                current_filter + 1
                            ) % len(FILTER_NAMES)

                            trigger_transition()

                            state["last_trigger"] = now
                            state["start_z"] = get_pinch_z(hand_landmarks)


                        elif hand_label == "Left" and delta_z > Z_THRESHOLD:

                            current_filter = (
                                current_filter - 1
                            ) % len(FILTER_NAMES)

                            trigger_transition()

                            state["last_trigger"] = now
                            state["start_z"] = get_pinch_z(hand_landmarks)

                state["was_pinching"] = pinching

        avg_hand_size = sum(hand_sizes) / len(hand_sizes) if hand_sizes else 0

        if len(tip_points_norm) == 4 and avg_hand_size > 0:
            cx = sum(p[0] for p in tip_points_norm) / 4
            cy = sum(p[1] for p in tip_points_norm) / 4
            max_dist_from_center = max(
                distance(p, (cx, cy)) / avg_hand_size for p in tip_points_norm
            )
            converged_now = max_dist_from_center < CONVERGE_THRESHOLD

    # มือไหนหายไปจากเฟรม ให้ reset state ของมือนั้น กันค้าง
    for label in ("Right", "Left"):
        if label not in seen_labels:
            hand_state[label] = {
                "was_pinching": False,
                "start_z": None,
                "last_trigger": 0
            }

    if converged_now and not was_converged:
        is_activated = not is_activated
    was_converged = converged_now

    if is_activated and len(frame_points_px) == 4:
        sorted_points = sort_corners_clockwise(frame_points_px)
        img = apply_filter(img, sorted_points, current_filter)

        for i in range(4):
            p1 = sorted_points[i]
            p2 = sorted_points[(i + 1) % 4]
            cv2.line(img, p1, p2, (255, 255, 0), 2)
        for p in sorted_points:
            cv2.circle(img, p, 6, (255, 255, 0), -1)

    status_text = "ON" if is_activated else "OFF"
    status_color = (0, 255, 0) if is_activated else (0, 0, 255)

    cv2.putText(img, f"Status: {status_text}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

    if is_activated:
        cv2.putText(img, f"Filter: {FILTER_NAMES[current_filter]}", (50, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    if filter_transition:

        elapsed = time.time() - filter_transition

        if elapsed < TRANSITION_DURATION:

            alpha = 1 - elapsed / TRANSITION_DURATION

            flash = np.ones_like(img) * 255

            img = cv2.addWeighted(
                img,
                1-alpha*0.5,
                flash,
                alpha*0.5,
                0
            )

        else:
            filter_transition = 0

    cv2.imshow("Hand Tracking", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()