import os
import cv2
from google.colab import drive
from google.colab.patches import cv2_imshow

from utils import (
    preprocess_image,
    create_face_detector,
    load_model,
    predict_face,
    draw_face_box,
    draw_name
)

# -------------------------------------------------
# Mount Google Drive
# -------------------------------------------------
drive.mount('/content/gdrive')

# -------------------------------------------------
# 基本設定
# -------------------------------------------------
DATASET_PATH = "/content/gdrive/MyDrive/Colab Notebooks/training_figs/"

CASCADE_PATH = os.path.join(
    DATASET_PATH,
    "haarcascade_frontalface_default.xml"
)

MODEL_PATH = os.path.join(
    DATASET_PATH,
    "face.yml"
)

IMAGE_NAME = "figg_y_test1.jpg"

IMAGE_PATH = os.path.join(
    DATASET_PATH,
    IMAGE_NAME
)

# -------------------------------------------------
# 人物ID對應名稱
# -------------------------------------------------
NAME_MAP = {
    1: "楊凱婷",
    2: "黃琦幃",
    3: "吳家源"
}

CONFIDENCE_THRESHOLD = 60

# -------------------------------------------------
# 載入模型
# -------------------------------------------------
face_detector = create_face_detector(CASCADE_PATH)
recognizer = load_model(MODEL_PATH)

# -------------------------------------------------
# 讀取圖片
# -------------------------------------------------
img = cv2.imread(IMAGE_PATH)

if img is None:
    raise FileNotFoundError(f"找不到圖片：{IMAGE_PATH}")

gray = preprocess_image(img)

# -------------------------------------------------
# 偵測所有人臉
# -------------------------------------------------
faces = face_detector.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(50, 50)
)

if len(faces) == 0:
    print("未偵測到任何人臉")
    cv2_imshow(img)
    exit()

# -------------------------------------------------
# 僅辨識最大人臉
# -------------------------------------------------
x, y, w, h = max(
    faces,
    key=lambda rect: rect[2] * rect[3]
)

face_roi = gray[y:y+h, x:x+w]

face_id, confidence = predict_face(
    recognizer,
    face_roi,
    CONFIDENCE_THRESHOLD
)

if face_id is None:
    person_name = "未知人物"
else:
    person_name = NAME_MAP.get(face_id, "未知人物")

# -------------------------------------------------
# 繪製結果
# -------------------------------------------------
draw_face_box(img, (x, y, w, h))

draw_name(
    img,
    person_name,
    x,
    y - 10
)

print("========== Prediction ==========")
print(f"Image       : {IMAGE_NAME}")
print(f"Prediction  : {person_name}")
print(f"Confidence  : {confidence:.2f}")

cv2_imshow(img)