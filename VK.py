import cv2
import mediapipe as mp
from pynput.keyboard import Key, Controller

# Create keyboard controller
keyboard = Controller()

# Start webcam
video = cv2.VideoCapture(0)

# Access MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Get camera dimensions
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))

print(f'Camera height is {height}')
print(f'Camera width is {width}')

# Initialize hand detection model
hands = mp_hands.Hands(
    min_detection_confidence=0.8,
    min_tracking_confidence=0.5
)

# Fingertip landmark IDs
tipIds = [4, 8, 12, 16, 20]

# Initial state
state = "pause"

# ------------------------------
# Function to count fingers
# ------------------------------
def countFingers(frame, hand_landmarks, results):
    global state

    if hand_landmarks:

        for handNo in range(len(hand_landmarks)):

            landmarks = hand_landmarks[handNo].landmark
            fingers = []

            # Detect hand type
            handType = results.multi_handedness[handNo].classification[0].label

            # ---- THUMB ----
            if handType == "Right":
                if landmarks[4].x < landmarks[3].x:
                    fingers.append(1)
                else:
                    fingers.append(0)
            else:
                if landmarks[4].x > landmarks[3].x:
                    fingers.append(1)
                else:
                    fingers.append(0)

            # ---- OTHER 4 FINGERS ----
            for i in range(1, 5):
                if landmarks[tipIds[i]].y < landmarks[tipIds[i] - 2].y:
                    fingers.append(1)
                else:
                    fingers.append(0)

            total = fingers.count(1)

            # ---- PLAY ----
            if total == 4 and state != "play":
                state = "play"
                keyboard.press(Key.space)
                keyboard.release(Key.space)
                print("Video Played")

            # ---- PAUSE ----
            if total == 0 and state == "play":
                state = "pause"
                keyboard.press(Key.space)
                keyboard.release(Key.space)
                print("Video Paused")

            # Display state on screen
            cv2.putText(frame, f"State: {state.upper()}",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        3)

# Custom landmark style
landmark_style = mp_drawing.DrawingSpec(
    color=(255, 0, 255),
    thickness=4,
    circle_radius=6
)

# Custom connection style
connection_style = mp_drawing.DrawingSpec(
    color=(0, 255, 255),
    thickness=3
)

# ------------------------------
# Main Loop
# ------------------------------
while True:

    ret, frame = video.read()
    if not ret:
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb)

    hand_landmarks = results.multi_hand_landmarks

    if hand_landmarks:

        # Call finger counting
        countFingers(frame, hand_landmarks, results)

        # Draw landmarks
        for landmarks in hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_hands.HAND_CONNECTIONS,
                landmark_drawing_spec=landmark_style,
                connection_drawing_spec=connection_style
            )

    # Show window
    cv2.imshow("Gesture Video Controller", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Release resources
video.release()
cv2.destroyAllWindows()
