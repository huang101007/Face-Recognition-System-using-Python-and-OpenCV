import os
import csv
import cv2
from google.colab import drive

from utils import (
    preprocess_image,
    create_face_detector,
    load_model,
    predict_face,
    calculate_accuracy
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

RESULT_PATH = os.path.join(
    DATASET_PATH,
    "batch_result.csv"
)

CONFIDENCE_THRESHOLD = 60

# -------------------------------------------------
# 人物資料
# -------------------------------------------------
TEST_SETS = {
    "楊凱婷": ("figg_y_test", 15, 1),
    "黃琦幃": ("figg_h_test", 15, 2),
    "吳家源": ("figg_w_test", 15, 3)
}

NAME_MAP = {
    1: "楊凱婷",
    2: "黃琦幃",
    3: "吳家源"
}

# -------------------------------------------------
# 載入模型
# -------------------------------------------------
face_detector = create_face_detector(CASCADE_PATH)
recognizer = load_model(MODEL_PATH)

# -------------------------------------------------
# 統計資料
# -------------------------------------------------
total = 0
correct = 0

person_total = {name: 0 for name in TEST_SETS}
person_correct = {name: 0 for name in TEST_SETS}

unknown_count = 0

results = []

print("========== Batch Testing ==========\n")

# -------------------------------------------------
# 開始測試
# -------------------------------------------------
for true_name, (prefix, image_num, true_id) in TEST_SETS.items():

    print(f"測試人物：{true_name}")

    for i in range(image_num):

        filename = os.path.join(
            DATASET_PATH,
            f"{prefix}{i}.jpg"
        )

        img = cv2.imread(filename)

        if img is None:
            print(f"讀取失敗：{filename}")
            continue

        gray = preprocess_image(img)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50,50)
        )

        total += 1
        person_total[true_name] += 1

        if len(faces) == 0:

            predicted_name = "未知人物"
            confidence = -1
            unknown_count += 1

        else:

            x, y, w, h = max(
                faces,
                key=lambda rect: rect[2]*rect[3]
            )

            face_roi = gray[y:y+h, x:x+w]

            face_id, confidence = predict_face(
                recognizer,
                face_roi,
                CONFIDENCE_THRESHOLD
            )

            if face_id is None:

                predicted_name = "未知人物"
                unknown_count += 1

            else:

                predicted_name = NAME_MAP.get(
                    face_id,
                    "未知人物"
                )

        if predicted_name == true_name:

            correct += 1
            person_correct[true_name] += 1

        results.append([
            filename,
            true_name,
            predicted_name,
            confidence
        ])

        print(
            f"{os.path.basename(filename):20}"
            f" -> {predicted_name:6}"
            f" Confidence={confidence:.2f}"
        )

    print()

# -------------------------------------------------
# Accuracy
# -------------------------------------------------
overall_accuracy = calculate_accuracy(
    correct,
    total
)

# -------------------------------------------------
# 顯示結果
# -------------------------------------------------
print("========================================")
print("測試完成")
print("========================================")

print(f"\n總測試圖片：{total}")
print(f"正確辨識：{correct}")
print(f"Unknown：{unknown_count}")
print(f"Overall Accuracy：{overall_accuracy:.2f}%")

print("\n===== 各人物辨識率 =====")

for person in TEST_SETS:

    acc = calculate_accuracy(
        person_correct[person],
        person_total[person]
    )

    print(
        f"{person:6}"
        f"：{person_correct[person]}"
        f"/"
        f"{person_total[person]}"
        f" ({acc:.2f}%)"
    )

# -------------------------------------------------
# 匯出CSV
# -------------------------------------------------
with open(
    RESULT_PATH,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Image",
        "Ground Truth",
        "Prediction",
        "Confidence"
    ])

    writer.writerows(results)

print(f"\n測試結果已輸出：{RESULT_PATH}")