import cv2
import numpy as np

# Try to use webcam, fallback to synthetic frames
cap = cv2.VideoCapture(0)
use_synthetic = False
frame_count = 0

# Test if webcam actually works
success, test_frame = cap.read()
if not success:
    print("Webcam not available. Using synthetic test frames...")
    use_synthetic = True
    cap.release()
    cap = None

while True:
    if not use_synthetic:
        success, frame = cap.read()
        if not success:
            print("Unable to access webcam, switching to synthetic frames...")
            use_synthetic = True
            cap.release()
            cap = None
    
    if use_synthetic:
        # Create synthetic test frame with moving hand-like shape
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
        # Add a simple circle to simulate a hand
        center_x = 320 + int(50 * np.sin(frame_count * 0.05))
        center_y = 240 + int(50 * np.cos(frame_count * 0.05))
        cv2.circle(frame, (center_x, center_y), 50, (200, 100, 100), -1)
        frame_count += 1
        if frame_count > 500:
            print("Test completed")
            break
    else:
        frame_count += 1

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 40, 80], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    gesture = "No hand detected"

    if contours:
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)

        if area > 1000:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            hull = cv2.convexHull(contour, returnPoints=False)
            if len(hull) > 3:
                defects = cv2.convexityDefects(contour, hull)
                if defects is not None:
                    count = 0
                    for defect in defects:
                        s, e, f, d = defect[0] if defect.ndim == 2 else defect
                        if d > 10000:
                            count += 1
                    gesture = "Open Hand" if count >= 2 else "Fist"

    cv2.putText(frame, f"Gesture: {gesture}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if cap is not None:
    cap.release()
cv2.destroyAllWindows()