import os
import cv2
import numpy as np
from google.colab import drive

from utils import (
    preprocess_image,
    detect_biggest_face,
    create_recognizer,
    create_face_detector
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

os.chdir(DATASET_PATH)

# -------------------------------------------------
# 建立分類器
# -------------------------------------------------
face_detector = create_face_detector(CASCADE_PATH)
recognizer = create_recognizer()

# -------------------------------------------------
# 訓練人物設定
# -------------------------------------------------
people = [
    {
        "prefix": "figg_y",
        "count": 52,
        "id": 1
    },
    {
        "prefix": "figg_h",
        "count": 77,
        "id": 2
    },
    {
        "prefix": "figg_w",
        "count": 56,
        "id": 3
    }
]

faces = []
labels = []

# -------------------------------------------------
# 讀取所有訓練圖片
# -------------------------------------------------
for person in people:

    print(f"\n讀取 {person['prefix']} ...")

    for i in range(person["count"] + 1):

        filename = os.path.join(
            DATASET_PATH,
            f"{person['prefix']}{i}.jpg"
        )

        img = cv2.imread(filename)

        if img is None:
            print(f"讀取失敗：{filename}")
            continue

        gray = preprocess_image(img)

        face = detect_biggest_face(
            gray,
            face_detector
        )

        if face is None:
            print(f"未偵測到人臉：{filename}")
            continue

        faces.append(face)
        labels.append(person["id"])

print("\n====================================")
print(f"共取得 {len(faces)} 張人臉")
print("開始訓練LBPH模型...")
print("====================================")

if len(faces) == 0:
    raise Exception("沒有任何可訓練的人臉")

recognizer.train(
    faces,
    np.array(labels)
)

recognizer.save(MODEL_PATH)

print("\n模型訓練完成！")
print(f"模型已儲存：{MODEL_PATH}")