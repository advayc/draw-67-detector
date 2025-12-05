#!/usr/bin/env python3
"""
Multi-Person Hand Drawing Application
Uses MediaPipe for hand detection to enable collaborative drawing
- Left hand draws in BLUE
- Right hand draws in RED
- Multiple people can draw simultaneously

c = clear
s = save
q = quit

"""

import cv2
import mediapipe as mp
import numpy as np
import time

# --- SETUP AND INITIALIZATION ---

# Initialize MediaPipe modules
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# --- CONFIGURATION CONSTANTS ---
CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720
CANVAS_SIZE = (CANVAS_WIDTH, CANVAS_HEIGHT)

# Performance settings
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 240

# Drawing settings
BRUSH_SIZE = 5

# Color settings (BGR format)
COLORS = {
    'Left': (255, 0, 0),    # Blue for left hand
    'Right': (0, 0, 255),   # Red for right hand
}

# Gesture detection thresholds
PINCH_THRESHOLD = 0.05  # Distance threshold for pinch gesture (drawing mode)

# --- HELPER FUNCTIONS ---

def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two normalized points"""
    return ((point1.x - point2.x)**2 + (point1.y - point2.y)**2)**0.5

def is_pinching(hand_landmarks):
    """Detect if thumb and index finger are pinched together"""
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    distance = calculate_distance(thumb_tip, index_tip)
    return distance < PINCH_THRESHOLD

def normalized_to_pixel(x, y, width, height):
    """Convert normalized coordinates (0-1) to pixel coordinates"""
    return int(x * width), int(y * height)

# --- MAIN LOGIC ---

print("Starting Hand Drawing Application...")
print("Controls:")
print("   - Pinch thumb and index finger to DRAW")
print("   - Open hand to PAUSE drawing")
print("   - Press 'c' to CLEAR canvas")
print("   - Press 's' to SAVE drawing")
print("   - Press 'q' to QUIT")
print("\nDrawing Colors:")
print("   - LEFT hand = BLUE 🔵")
print("   - RIGHT hand = RED 🔴")

# Start webcam capture
cap = cv2.VideoCapture(0)

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 60)

# Check if webcam is available
if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

# Create blank canvas
canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)

# Initialize window
cv2.namedWindow('Hand Drawing Canvas', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Hand Drawing Canvas', CANVAS_WIDTH, CANVAS_HEIGHT)

# Track previous finger positions for each hand
previous_positions = {}  # Key: hand_label, Value: (x, y)

# Position smoothing buffer
previous_smoothed = {}  # Key: hand_label, Value: (smoothed_x, smoothed_y)

# FPS calculation
fps_start_time = time.time()
fps_frame_count = 0
fps_text = "FPS: --"

print("Application started! Start drawing with your hands!")

# Instantiate MediaPipe Hands
with mp_hands.Hands(
    max_num_hands=4,  # Support up to 4 hands (2 people)
    model_complexity=0,  # Use fastest model for better performance
    min_detection_confidence=0.8,
    min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False

        # Process hand detection
        results_hands = hands.process(image_rgb)

        # Create a small camera preview overlay
        camera_preview = cv2.resize(frame, (320, 240))
        
        # Track which hands are currently detected
        current_hands = set()

        # Draw on canvas if hands are detected
        if results_hands.multi_hand_landmarks and results_hands.multi_handedness:
            for idx, hand_landmarks in enumerate(results_hands.multi_hand_landmarks):
                # Get hand label (Left or Right)
                handedness = results_hands.multi_handedness[idx]
                hand_label = handedness.classification[0].label
                current_hands.add(hand_label)

                # Get index finger tip position
                index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                
                # Convert to canvas pixel coordinates
                x, y = normalized_to_pixel(index_tip.x, index_tip.y, CANVAS_WIDTH, CANVAS_HEIGHT)

                # Exponential smoothing for smoother drawing
                alpha = 0.4  # Smoothing factor (0.1 = very smooth, 0.9 = responsive)
                if hand_label not in previous_smoothed:
                    smoothed_x, smoothed_y = x, y
                else:
                    prev_x, prev_y = previous_smoothed[hand_label]
                    smoothed_x = int(alpha * x + (1 - alpha) * prev_x)
                    smoothed_y = int(alpha * y + (1 - alpha) * prev_y)
                previous_smoothed[hand_label] = (smoothed_x, smoothed_y)
                smoothed_pos = (smoothed_x, smoothed_y)

                # Check if pinching (drawing mode)
                is_drawing = is_pinching(hand_landmarks)

                # Get color for this hand
                color = COLORS.get(hand_label, (0, 255, 0))  # Default to green if unknown

                # Draw on canvas if pinching and have previous position
                if is_drawing and hand_label in previous_positions:
                    prev_pos = previous_positions[hand_label]
                    cv2.line(canvas, prev_pos, smoothed_pos, color, BRUSH_SIZE, cv2.LINE_AA)

                # Update previous position
                if is_drawing:
                    previous_positions[hand_label] = smoothed_pos
                    # Draw current drawing point indicator
                    cv2.circle(canvas, smoothed_pos, BRUSH_SIZE + 2, color, -1)
                else:
                    # Clear previous position when not drawing
                    if hand_label in previous_positions:
                        del previous_positions[hand_label]

                # Draw hand skeleton on camera preview for debugging
                mp_drawing.draw_landmarks(
                    camera_preview,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=color, thickness=2))

                # Draw hand label on camera preview
                preview_x, preview_y = normalized_to_pixel(index_tip.x, index_tip.y, 320, 240)
                status = "DRAWING" if is_drawing else "PAUSED"
                cv2.putText(camera_preview, f"{hand_label}: {status}", 
                           (preview_x - 50, preview_y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        # Clear position buffers for hands that are no longer detected
        hands_to_remove = []
        for hand_label in previous_smoothed.keys():
            if hand_label not in current_hands:
                hands_to_remove.append(hand_label)
        for hand_label in hands_to_remove:
            del previous_smoothed[hand_label]
            if hand_label in previous_positions:
                del previous_positions[hand_label]

        # Overlay camera preview on canvas (top-left corner)
        canvas[10:250, 10:330] = camera_preview

        # Add instructions overlay
        overlay_y = CANVAS_HEIGHT - 100
        cv2.putText(canvas, "[C]lear | [S]ave | [Q]uit", 
                   (10, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Pinch thumb + index finger to DRAW", 
                   (10, overlay_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "LEFT hand = BLUE | RIGHT hand = RED", 
                   (10, overlay_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

        # Calculate and display FPS
        fps_frame_count += 1
        if time.time() - fps_start_time >= 1.0:
            fps_text = f"FPS: {fps_frame_count}"
            fps_frame_count = 0
            fps_start_time = time.time()
        cv2.putText(canvas, fps_text, (CANVAS_WIDTH - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Display canvas
        cv2.imshow('Hand Drawing Canvas', canvas)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            # Quit
            break
        elif key == ord('c'):
            # Clear canvas
            canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
            previous_positions.clear()
            previous_smoothed.clear()
            print("🧹 Canvas cleared!")
        elif key == ord('s'):
            # Save canvas
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"drawing_{timestamp}.png"
            cv2.imwrite(filename, canvas)
            print(f"💾 Drawing saved as: {filename}")

# --- CLEANUP ---
print("👋 Shutting down...")
cap.release()
cv2.destroyAllWindows()
print("✅ Application closed successfully!")
