# =========================
# 'c' to clear, 'r,g,b,y' to change colors
# =========================

import cv2
import numpy as np

# =========================
# 1. HSV RANGES FOR COLORS
# =========================
COLOR_RANGES = {
    "Red":    [(0, 120, 70), (10, 255, 255)],  # Red wraps around
    "Green":  [(36, 100, 50), (86, 255, 255)],
    "Blue":   [(94, 80, 2), (126, 255, 255)],
    "Yellow": [(15, 100, 100), (35, 255, 255)]
}

COLOR_KEYS = {
    ord('r'): "Red",
    ord('g'): "Green",
    ord('b'): "Blue",
    ord('y'): "Yellow"
}

# Default color
current_color = "Blue"

# =========================
# 2. INIT WEBCAM
# =========================
cap = cv2.VideoCapture(0)
trail = None

# =========================
# 3. MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for performance
    frame = cv2.resize(frame, (640, 480))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # =========================
    # MASK FOR SELECTED COLOR
    # =========================
    lower, upper = COLOR_RANGES[current_color]
    lower = np.array(lower)
    upper = np.array(upper)

    if current_color == "Red":
        # Handle red wrap-around
        lower2 = np.array([170, 120, 70])
        upper2 = np.array([180, 255, 255])
        mask1 = cv2.inRange(hsv, lower, upper)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)
    else:
        mask = cv2.inRange(hsv, lower, upper)

    # =========================
    # FIND LARGEST CONTOUR (OBJECT)
    # =========================
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    object_mask = np.zeros_like(mask)

    if contours:
        # Pick largest object
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 300:  # Ignore tiny noise
            cv2.drawContours(object_mask, [largest], -1, 255, -1)

    # =========================
    # EXTRACT COLOR PIXELS
    # =========================
    colored_pixels = cv2.bitwise_and(frame, frame, mask=object_mask)

    # =========================
    # INIT OR UPDATE TRAIL
    # =========================
    if trail is None:
        trail = np.zeros_like(frame)

    # Smooth and laggy trail
    trail = cv2.addWeighted(trail, 0.99, colored_pixels, 0.2, 0)

    # Overlay trail
    output = cv2.addWeighted(frame, 0.7, trail, 0.3, 0)

    # =========================
    # SHOW
    # =========================
    cv2.imshow("Trail", output)

    # =========================
    # KEY HANDLING
    # =========================
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break
    elif key in COLOR_KEYS:
        current_color = COLOR_KEYS[key]  # Switch color
    elif key == ord('c'):  # Clear trail
        trail = np.zeros_like(frame)

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()
