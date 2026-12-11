import os
import ctypes
import cv2
import numpy as np

# 1. Load the Haar Cascade XML from the same folder as this script
base_dir = os.path.dirname(os.path.abspath(__file__))
xml_path = os.path.join(base_dir, "haarcascade_frontalface_default.xml")
face = cv2.CascadeClassifier(xml_path)

if face.empty():
    raise FileNotFoundError(f"Could not load XML file at: {xml_path}")

# 2. Detection settings (higher minNeighbors prevents false detections on chairs/objects)
settings = {
    "scaleFactor": 1.1,
    "minNeighbors": 5,
    "minSize": (60, 60)
}

def rotate_image(image, angle):
    if angle == 0:
        return image
    height, width = image.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 0.9)
    return cv2.warpAffine(image, rot_mat, (width, height), flags=cv2.INTER_LINEAR)

def rotate_point(pos, img, angle):
    if angle == 0:
        return pos
    x = pos[0] - img.shape[1] * 0.4
    y = pos[1] - img.shape[0] * 0.4
    newx = x * np.cos(np.radians(angle)) + y * np.sin(np.radians(angle)) + img.shape[1] * 0.4
    newy = -x * np.sin(np.radians(angle)) + y * np.cos(np.radians(angle)) + img.shape[0] * 0.4
    return int(newx), int(newy), pos[2], pos[3]

# 3. Open webcam using DirectShow (prevents Windows MSMF camera crash)
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

no_face_frames = 0
LOCK_AFTER_FRAMES = 30  # Adjust higher for a longer delay before locking

print("Face detector running. Press 'q' in the video window to quit.")

while True:
    ret, img = camera.read()
    
    # Skip blank frames while the camera warms up
    if not ret or img is None:
        continue

    detected = ()
    for angle in [0, -25, 25]:
        rimg = rotate_image(img, angle)
        detected = face.detectMultiScale(rimg, **settings)
        if len(detected):
            detected = [rotate_point(detected[-1], img, -angle)]
            break

    # Draw box around detected face
    for x, y, w, h in detected[-1:]:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

    # Check if face is missing
    if len(detected) == 0:
        no_face_frames += 1
        cv2.putText(img, f"No face: {no_face_frames}/{LOCK_AFTER_FRAMES}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if no_face_frames >= LOCK_AFTER_FRAMES:
            print("No face detected. Locking PC...")
            ctypes.windll.user32.LockWorkStation()
            break
    else:
        no_face_frames = 0

    cv2.imshow("facedetect", img)

    # Press 'q' to manually close the program
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Clean up camera and windows properly
camera.release()
cv2.destroyAllWindows()
