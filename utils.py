import cv2


# -------------------------------------------------
# 建立Haar Cascade分類器
# -------------------------------------------------
def create_face_detector(cascade_path):
    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise FileNotFoundError(
            f"無法載入Haar Cascade模型：{cascade_path}"
        )

    return detector


# -------------------------------------------------
# 建立LBPH辨識器
# -------------------------------------------------
def create_recognizer():
    return cv2.face.LBPHFaceRecognizer_create()


# -------------------------------------------------
# 影像前處理
# 灰階 + 直方圖均衡化
# -------------------------------------------------
def preprocess_image(img):

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.equalizeHist(gray)

    return gray


# -------------------------------------------------
# 擷取最大人臉
# 回傳Resize後的人臉
# 若沒有偵測到人臉則回傳None
# -------------------------------------------------
def detect_biggest_face(
        gray,
        detector,
        face_size=(200, 200),
        scale_factor=1.1,
        min_neighbors=5,
        min_size=(50, 50)
):

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(
        faces,
        key=lambda rect: rect[2] * rect[3]
    )

    face = gray[y:y+h, x:x+w]

    face = cv2.resize(
        face,
        face_size
    )

    return face


# -------------------------------------------------
# 在圖片上畫出人臉框
# -------------------------------------------------
def draw_face_box(
        img,
        rect,
        color=(0, 255, 0),
        thickness=2
):

    x, y, w, h = rect

    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        color,
        thickness
    )


# -------------------------------------------------
# 在圖片上顯示辨識結果
# -------------------------------------------------
def draw_name(
        img,
        text,
        x,
        y,
        color=(0, 255, 0)
):

    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2,
        cv2.LINE_AA
    )


# -------------------------------------------------
# 載入已訓練模型
# -------------------------------------------------
def load_model(model_path):

    recognizer = create_recognizer()

    recognizer.read(model_path)

    return recognizer


# -------------------------------------------------
# 人臉辨識
# 回傳
# id
# confidence
# -------------------------------------------------
def predict_face(
        recognizer,
        face,
        threshold=60
):

    face = cv2.resize(
        face,
        (200, 200)
    )

    face_id, confidence = recognizer.predict(face)

    if confidence < threshold:
        return face_id, confidence

    return None, confidence


# -------------------------------------------------
# Confidence轉成文字
# -------------------------------------------------
def get_name(face_id, name_map):

    if face_id is None:
        return "未知人物"

    return name_map.get(face_id, "未知人物")


# -------------------------------------------------
# 計算Accuracy
# -------------------------------------------------
def calculate_accuracy(correct, total):

    if total == 0:
        return 0

    return correct / total * 100