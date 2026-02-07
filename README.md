# Drone-Gesture-Control-Hybrid
A hybrid CNN + MediaPipe system + facemesh for real-time drone navigation

Epoch 10/10
114/114 ━━━━━━━━━━━━━━━━━━━━ 48s 417ms/step - accuracy: 0.9879 - loss: 0.0325 - val_accuracy: 0.9989 - val_loss: 0.0042

I made an intelligent flight control interface designed to replace traditional hardware with human biometric signals. This system utilizes a "Tri-Factor" fusion engine to ensure stable and intuitive drone navigation.

Why Tri-Factor Fusion?

Most gesture controllers rely on a single data stream, which leads to jitter or accidental commands. My project solves this by fusing three distinct AI sources to create a "voting" system for every command:

1. MediaPipe Hands (The Skeletal Logic) 
* Role: Tracks 21 3D landmarks for high-speed coordinate mapping.
* Contribution: It handles the Proportional Speed Control. It tells the drone exactly how far the hand is from the center of the frame.


2. Custom CNN (The Visual Logic)
*Role: A model trained on a massive custom dataset,trained to identify hand textures.
*Dataset Quality: To ensure absolute reliability, we collected and trained on over 700 images per gesture, including variations in lighting, background, and hand orientation. 
* Contribution:It differentiates between a Front Palm (Forward) and Back Palm(Backward). Skeletal models often fail here because the bone structure looks identical from both sides; our CNN identifies skin vs. knuckles to ensure the drone flies in the correct direction.


3.  MediaPipe FaceMesh (The Safety Logic) 
* Role: Monitors 468 facial landmarks to provide auxiliary gimbal control.
* Contribution: It handles the Scream-Stop novelty and Head-Tilt camera movement, acting as a secondary layer of interaction beyond just the hands. move head right to move the camera right , move head left to move the camera to left...

Dynamic Speed Control (Proportional Velocity)

Depth-Based Gesture Throttle

- Logic: Speed is controlled by how close or far your hand is from the camera.
- Precision Mode: Hand farther away → low velocity, ideal for stable indoor flight.
- Sport Mode: Hand closer to the camera → velocity increases smoothly for fast maneuvers.
- Benefit: Natural “push-to-accelerate, pull-to-brake” control, just like a real throttle stick.

Why it matters
Step 1,MediaPipe detects the hand.,It "crops" the image so the CNN only looks at the hand, not the background.
Step 2,"MediaPipe calculates x,y,z.","This sets the Drone's Speed and Direction
Step 3 ,CNN classifies the gesture.,"This determines the Drone's State (Take-off, Land, Flip).
Step 4,Both must agree.,"High safety: The drone won't take off unless both models see the "Open Palm."



 Navigation & Command Mapping

| Gesture | Command | Flight Action |
| --- | --- | --- |
| 👍 **Thumbs Up** | 🛫 **Take-off** | Motor ignition and auto-hover. |
| 👎 **Thumbs Down** | 🛬 **Land** | Controlled descent to ground. |
| 🖐️ **Open Palm** | ⬆️ **Forward**  |
| 🤚 **Back Palm** | ⬇️ **Backward** |
| 👈 **Index Left** | ⬅️ **Move Left** | Lateral Roll to the left. |
| 👉 **Index Right** | ➡️ **Move Right** | Lateral Roll to the right. |
| ✊ **Fist** | 🛑 **STOP** | Standard hover / Manual motor cut-off. |
| 😱 **Scream!** | 🚨 **EMERGENCY** | **FaceMesh Trigger:** Immediate motor cut-off. |
|✌️ V-Sign Flip| Automated 360° aerial stunt.


Novelty Features

1. Instinctual "Scream-Stop" 😱

In high-stress emergency situations, a pilot’s hands may drop, but their facial reaction is instinctual. By calculating the **Mouth Aspect Ratio (MAR)** via FaceMesh, Aero-Sense detects a "scream" (wide-open mouth) to trigger an immediate emergency motor kill.

2. Biometric Gimbal Control 

While your hands navigate, your head movements control the camera of the drone. By tracking head tilt vectors via FaceMesh, the system translates your movement into real-time camera gimbal panning.


STOP GESTURE VIDEO https://youtu.be/AFmX-2dgwJg?feature=shared

Epoch 10/10
114/114 ━━━━━━━━━━━━━━━━━━━━ 48s 417ms/step - accuracy: 0.9879 - loss: 0.0325 - val_accuracy: 0.9989 - val_loss: 0.0042


m
youtube demo video : https://youtu.be/F2pN3qNcrKc?si=WrceXafOIvAIZ22g
