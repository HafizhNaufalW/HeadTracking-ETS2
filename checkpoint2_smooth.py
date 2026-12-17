from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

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
          float(euler_angles[1][0]),  # Yaw
          float(euler_angles[0][0]),  # Pitch
          float(euler_angles[2][0]),  # Roll
      ],
      dtype=np.float64,
  )


# Pengaturan smoothing (0.05 = sangat halus/agak lambat, 0.5 = responsif/agak goyang)
ALPHA = 0.2
smoothed_pose = np.zeros(6, dtype=np.float64)  # [yaw, pitch, roll, x, y, z]
center_offset = np.zeros(6, dtype=np.float64)
initialized = False

cap = cv2.VideoCapture(0)
frame_idx = 0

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
    image_points = []
    for idx in LANDMARK_IDS:
      x_px = int(lm[idx].x * w)
      y_px = int(lm[idx].y * h)
      image_points.append((x_px, y_px))
      cv2.circle(frame, (x_px, y_px), 3, (0, 255, 0), -1)

    image_points_np = np.array(image_points, dtype=np.float64)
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
        image_points_np,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if success:
      angles = rot_vec_to_euler(rot_vec)
      pos = np.array([float(v[0]) for v in trans_vec], dtype=np.float64)
      raw_pose = np.concatenate((angles, pos))

      # Exponential Moving Average (smoothing)
      if not initialized:
        smoothed_pose = raw_pose.copy()
        initialized = True
      else:
        smoothed_pose = ALPHA * raw_pose + (1.0 - ALPHA) * smoothed_pose

      # Kurangi dengan offset kalibrasi (titik netral)
      rel_pose = smoothed_pose - center_offset
      yaw, pitch, roll, tx, ty, tz = rel_pose

      cv2.putText(
          frame,
          f"Yaw: {yaw:6.1f}  Pitch: {pitch:6.1f}  Roll: {roll:6.1f}",
          (15, 30),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.65,
          (0, 255, 255),
          2,
      )
      cv2.putText(
          frame,
          f"X: {tx:6.1f}  Y: {ty:6.1f}  Z: {tz:6.1f}",
          (15, 60),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.65,
          (255, 200, 0),
          2,
      )
      cv2.putText(
          frame,
          "Tekan 'c' = Re-center | ESC = Keluar",
          (15, h - 20),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.55,
          (200, 200, 200),
          1,
      )

  cv2.imshow("Checkpoint 2 - Smoothed Pose", frame)
  key = cv2.waitKey(1) & 0xFF
  if key == 27:  # ESC
    break
  elif key == ord("c") and raw_pose is not None:
    center_offset = smoothed_pose.copy()
    print("Re-center berhasil!")

landmarker.close()
cap.release()
cv2.destroyAllWindows()
