import cv2
import mediapipe as mp
import os
import numpy as np
# The fix: Importing from mediapipe.python.solutions directly
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw

# --- CONFIG ---
IMG_SIZE = 128
DATA_DIR = "dataset"
# 8 Gestures for your Drone Project
CLASSES = ["take_off", "land", "forward", "backward", "left", "right", "flip", "stop"]

# Create folders for each gesture
for cls in CLASSES:
    os.makedirs(os.path.join(DATA_DIR, cls), exist_ok=True)

# Initialize MediaPipe Hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1, 
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

print("--- DATA COLLECTION STARTED ---")
print("Instructions:")
for i, cls in enumerate(CLASSES):
    print(f"Hold key '{i}' for: {cls}")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Flip for mirror view (easier for you to see)
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)
    
    hand_img = None
    
    if result.multi_hand_landmarks:
        for hand_lms in result.multi_hand_landmarks:
            # 1. Draw landmarks so you know it's working
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            # 2. Get Bounding Box Coordinates
            x_min, y_min = w, h
            x_max, y_max = 0, 0
            
            for lm in hand_lms.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x)
                y_max = max(y_max, y)
            
            # 3. Add padding to the crop (so it's not too tight)
            padding = 40
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)
            
            # 4. Crop the hand and resize it
            hand_img = frame[y_min:y_max, x_min:x_max]
            
            if hand_img.size != 0:
                hand_img = cv2.resize(hand_img, (IMG_SIZE, IMG_SIZE))
                # Show the cropped version in a small window
                cv2.imshow("What the CNN will see", hand_img)

    # Main camera display
    cv2.imshow("Hand Capture - Press 0-7", frame)
    
    key = cv2.waitKey(1)
    if key == ord('q'): break
    
    # 5. Save Logic: If you press a number between 0 and 7
    if 48 <= key <= 55 and hand_img is not None:
        idx = key - 48
        category = CLASSES[idx]
        # Count existing files to name the next one correctly
        count = len(os.listdir(os.path.join(DATA_DIR, category)))
        path = os.path.join(DATA_DIR, category, f"{count}.jpg")
        cv2.imwrite(path, hand_img)
        
        # Visual feedback in the terminal
        if count % 10 == 0: # Print every 10 images to avoid spam
            print(f"Captured {count} images for {category}...")

cap.release()
cv2.destroyAllWindows()