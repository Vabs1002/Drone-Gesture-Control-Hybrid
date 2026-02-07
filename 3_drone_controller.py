import cv2
import mediapipe as mp
import tensorflow as tf
import numpy as np
import time
import warnings
from drone_utils import send_command, emergency_stop

# 1. SYSTEM CONFIG & SUPPRESSION
warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

# 2. LOAD TRAINED CNN MODEL
try:
    model = tf.keras.models.load_model('drone_gesture_model.h5')
    print("SUCCESS: Invictus Model Loaded")
except Exception as e:
    print(f"CRITICAL ERROR: {e}")

# IMPORTANT: Alphabetical order to match dataset folders
CLASSES = ["backward", "flip", "forward", "land", "left", "right", "stop", "take_off"]

# 3. INITIALIZE COMPUTER VISION FRAMEWORKS
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

cap = cv2.VideoCapture(0)
last_command = "HOVER"
current_speed = 30
emergency_mode = False
last_face_time = time.time()
mouth_open_frames = 0

print("--- SYSTEM READY: STARTING PILOT HUD ---")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1) # Mirror mode
    frame = cv2.resize(frame, (640, 480)) 
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- LAYER 1: HEAD STEERING & BIOMETRICS (MediaPipe) ---
    face_results = face_mesh.process(rgb_frame)
    head_action = "CENTERED"
    
    if face_results.multi_face_landmarks:
        last_face_time = time.time() 
        lm = face_results.multi_face_landmarks[0].landmark
        
        # A. SOS Logic (Mouth Aspect Ratio)
        mouth_dist = abs(lm[13].y - lm[14].y)
        if mouth_dist > 0.05: 
            mouth_open_frames += 1
            if mouth_open_frames > 12: emergency_mode = True
        else: mouth_open_frames = 0

        # B. Head-Tilt Steering (Nose Position)
        nose_x = lm[1].x
        if nose_x < 0.4: head_action = "TILT LEFT"; send_command("LEFT", 30)
        elif nose_x > 0.6: head_action = "TILT RIGHT"; send_command("RIGHT", 30)
    else:
        # Pilot-Loss Fail-safe
        if time.time() - last_face_time > 3.0: emergency_mode = True

    # --- LAYER 2: HAND GESTURE & THROTTLE (CNN + CV) ---
    if not emergency_mode:
        hand_results = hands.process(rgb_frame)
        if hand_results.multi_hand_landmarks:
            for hand_lms in hand_results.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                
                # Calculate hand area for Z-Axis Speed
                x_pts = [l.x for l in hand_lms.landmark]
                y_pts = [l.y for l in hand_lms.landmark]
                x_min, x_max = int(min(x_pts) * w), int(max(x_pts) * w)
                y_min, y_max = int(min(y_pts) * h), int(max(y_pts) * h)
                
                hand_area = (x_max - x_min) * (y_max - y_min)
                current_speed = int(np.clip((hand_area - 5000) / 400, 20, 100))

                # CNN Texture Prediction
                hand_img = frame[max(0, y_min-25):min(h, y_max+25), max(0, x_min-25):min(w, x_max+25)]
                if hand_img.size != 0:
                    hand_input = cv2.resize(hand_img, (128, 128)) / 255.0
                    hand_input = np.expand_dims(hand_input, axis=0)
                    
                    prediction = model.predict(hand_input, verbose=0)
                    last_command = CLASSES[np.argmax(prediction)].upper()
                    
                    if last_command in ["FORWARD", "BACKWARD"]:
                        send_command(last_command, current_speed)
                    else:
                        send_command(last_command, 30)
        else:
            last_command = "HOVER"
            current_speed = 0

    # --- LAYER 3: THE AVIONICS HUD ---
    if emergency_mode:
        emergency_stop()
        overlay = frame.copy()
        if int(time.time() * 5) % 2 == 0: # Flash Effect
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.putText(frame, "!!! EMERGENCY SOS !!!", (w//2-200, h//2), 2, 1.1, (0,0,255), 3)
    else:
        # Status HUD (Top Left)
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.putText(frame, f"NAV: {last_command}", (20, 40), 2, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"HEAD: {head_action}", (w//2-80, 40), 2, 0.6, (255, 255, 0), 1)
        
        # --- FIXED THROTTLE HUD (Text + Bar) ---
        cv2.rectangle(frame, (w-230, 15), (w-10, 55), (0, 0, 0), -1) # Background Box
        bar_w = int((current_speed / 100) * 200) 
        cv2.rectangle(frame, (w-220, 25), (w-220 + bar_w, 45), (0, 255, 255), -1)
        cv2.putText(frame, f"THR: {current_speed}%", (w-215, 42), 2, 0.6, (255, 255, 255), 2)

    cv2.imshow("Invictus Pilot Interface", frame)
    
    key = cv2.waitKey(1)
    if key == ord('r'): emergency_mode = False 
    if key == ord('q'): break

cap.release()
cv2.destroyAllWindows()