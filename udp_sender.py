import json
from pathlib import Path
import socket
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

UDP_IP = "127.0.0.1"
UDP_PORT = 4242
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"
if not MODEL_PATH.exists():
  raise FileNotFoundError(f"Model belum ketemu di: {MODEL_PATH}")

base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

LANDMARK_IDS = [1, 152, 33, 263, 61, 291]
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1),
    ],
    dtype=np.float64,
)


def rot_vec_to_euler(rot_vec):
  rmat, _ = cv2.Rodrigues(rot_vec)
  proj_matrix = np.hstack((rmat, np.zeros((3, 1))))
  _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
  return np.array(
      [
          float(euler_angles[1][0]),  # yaw
          float(euler_angles[0][0]),  # pitch
          float(euler_angles[2][0]),  # roll
      ],
      dtype=np.float64,
  )


ALPHA = 0.2
smoothed_pose = np.zeros(6, dtype=np.float64)
center_offset = np.zeros(6, dtype=np.float64)
initialized = False

cap = cv2.VideoCapture(0)
frame_idx = 0

try:
  while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
      break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    frame_idx += 1
    timestamp_ms = int(frame_idx * (1000.0 / 30.0))
    results = landmarker.detect_for_video(mp_image, timestamp_ms)

    raw_pose = None
    if results.face_landmarks:
      lm = results.face_landmarks[0]
      image_points = np.array(
          [(lm[idx].x * w, lm[idx].y * h) for idx in LANDMARK_IDS],
          dtype=np.float64,
      )

      focal_length = w
      center = (w / 2.0, h / 2.0)
      camera_matrix = np.array(
          [
              [focal_length, 0.0, center[0]],
              [0.0, focal_length, center[1]],
              [0.0, 0.0, 1.0],
          ],
          dtype=np.float64,
      )
      dist_coeffs = np.zeros((4, 1), dtype=np.float64)

      success, rot_vec, trans_vec = cv2.solvePnP(
          MODEL_POINTS,
          image_points,
          camera_matrix,
          dist_coeffs,
          flags=cv2.SOLVEPNP_ITERATIVE,
      )

      if success:
        angles = rot_vec_to_euler(rot_vec)
        pos = np.array([float(v[0]) for v in trans_vec], dtype=np.float64)
        raw_pose = np.concatenate((angles, pos))

        if not initialized:
          smoothed_pose = raw_pose.copy()
          initialized = True
        else:
          smoothed_pose = ALPHA * raw_pose + (1.0 - ALPHA) * smoothed_pose

        yaw, pitch, roll, tx, ty, tz = smoothed_pose - center_offset
        payload = {
            "yaw": round(float(yaw), 2),
            "pitch": round(float(pitch), 2),
            "roll": round(float(roll), 2),
            "x": round(float(tx), 2),
            "y": round(float(ty), 2),
            "z": round(float(tz), 2),
        }
        sock.sendto(json.dumps(payload).encode("utf-8"), (UDP_IP, UDP_PORT))

        cv2.putText(
            frame,
            f"Yaw:{yaw:5.1f} Pitch:{pitch:5.1f} Roll:{roll:5.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            "c=Re-center | q/ESC=Keluar | UDP:4242",
            (15, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
        )

    cv2.imshow("Checkpoint 3 - UDP Sender", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord("q"):
      break
    elif key == ord("c") and raw_pose is not None:
      center_offset = smoothed_pose.copy()
      print("Re-center berhasil!")
finally:
  sock.close()
  landmarker.close()
  cap.release()
  cv2.destroyAllWindows()
