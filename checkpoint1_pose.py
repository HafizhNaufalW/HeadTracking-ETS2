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
  return (
      float(euler_angles[1][0]),
      float(euler_angles[0][0]),
      float(euler_angles[2][0]),
  )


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
      yaw, pitch, roll = rot_vec_to_euler(rot_vec)
      tx, ty, tz = [float(v[0]) for v in trans_vec]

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

      nose_end_3d = np.array([(0.0, 0.0, 100.0)], dtype=np.float64)
      nose_end_2d, _ = cv2.projectPoints(
          nose_end_3d, rot_vec, trans_vec, camera_matrix, dist_coeffs
      )
      p1 = (int(image_points_np[0][0]), int(image_points_np[0][1]))
      p2 = (int(nose_end_2d[0][0][0]), int(nose_end_2d[0][0][1]))
      cv2.line(frame, p1, p2, (0, 0, 255), 2)

  cv2.imshow("Checkpoint 1 - Face Pose", frame)
  if cv2.waitKey(1) & 0xFF == 27:
    break

landmarker.close()
cap.release()
cv2.destroyAllWindows()
