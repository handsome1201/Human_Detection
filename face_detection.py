import cv2
import os
import numpy as np

def preprocess_image(image):
    """이미지 전처리 - 선명도와 대비 향상"""
    # LAB 색공간으로 변환하여 밝기 채널만 균등화
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    # 샤프닝
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)

    return sharpened

def check_skin_color(image, box):
    """피부색 체크로 False Positive 줄이기"""
    x, y, w, h = box
    roi = image[y:y+h, x:x+w]

    if roi.size == 0:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # 피부색 범위 (더 넓게)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    skin_ratio = np.count_nonzero(mask) / (w * h)

    return skin_ratio > 0.10  # 10% 이상 피부색

def detect_faces(image_path):
    """
    Face Detection - Haar Cascade (다중 스케일 + 전처리 + 필터링)
    """
    image = cv2.imread(image_path)
    if image is None:
        return 0

    original = image.copy()

    # 전처리
    enhanced = preprocess_image(image)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    # Haar Cascade 로드 (정면 + 프로필)
    frontal_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')

    all_faces = []

    # 다중 스케일로 이미지 확대하여 작은 얼굴 검출
    scales = [1.0, 1.5, 2.0]

    for scale in scales:
        if scale != 1.0:
            scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        else:
            scaled = gray

        # 1. 정면 얼굴 - 작은 얼굴도 검출
        faces1 = frontal_cascade.detectMultiScale(
            scaled,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(15, 15),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # 스케일 보정
        for (x, y, w, h) in faces1:
            all_faces.append((int(x/scale), int(y/scale), int(w/scale), int(h/scale)))

        # 2. 프로필 얼굴 (측면)
        faces2 = profile_cascade.detectMultiScale(
            scaled,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(15, 15),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        for (x, y, w, h) in faces2:
            all_faces.append((int(x/scale), int(y/scale), int(w/scale), int(h/scale)))

    # 중복 제거 (NMS) + 필터링
    final_faces = []
    for face in all_faces:
        x, y, w, h = face

        # 1. 가로세로 비율 체크 (얼굴 형태)
        aspect_ratio = w / h if h > 0 else 0
        if not (0.6 <= aspect_ratio <= 1.5):
            continue

        # 2. 크기 체크
        img_h, img_w = image.shape[:2]
        box_area = w * h
        image_area = img_h * img_w
        area_ratio = box_area / image_area if image_area > 0 else 0
        if not (0.005 <= area_ratio <= 0.6):  # 이미지의 0.5% ~ 60%
            continue

        # 3. 피부색 체크
        if not check_skin_color(image, (x, y, w, h)):
            continue

        # 4. 중복 체크
        is_duplicate = False
        for final_face in final_faces:
            fx, fy, fw, fh = final_face
            # IoU 기반 중복 판단
            x1 = max(x, fx)
            y1 = max(y, fy)
            x2 = min(x + w, fx + fw)
            y2 = min(y + h, fy + fh)

            if x1 < x2 and y1 < y2:
                inter_area = (x2 - x1) * (y2 - y1)
                area1 = w * h
                area2 = fw * fh
                union_area = area1 + area2 - inter_area
                iou = inter_area / union_area if union_area > 0 else 0

                if iou > 0.3:
                    is_duplicate = True
                    break

        if not is_duplicate:
            final_faces.append(face)

    # 그리기
    for i, (x, y, w, h) in enumerate(final_faces):
        cv2.rectangle(original, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(original, f'Face {i+1}', (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 저장
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, 'results')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, os.path.basename(image_path).replace('.png', '_face.png'))
    cv2.imwrite(output_path, original)

    return len(final_faces)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    dataset_path = os.path.join(project_root, 'human detection dataset', '1')

    all_files = os.listdir(dataset_path)
    image_files = [f for f in all_files if f.endswith(('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'))]
    image_files.sort(key=lambda x: int(x.split('.')[0]) if x.split('.')[0].isdigit() else 0)

    total = 0
    count = 0

    for filename in image_files:
        image_path = os.path.join(dataset_path, filename)
        if not os.path.exists(image_path):
            continue

        detections = detect_faces(image_path)
        total += detections
        count += 1

    print(f"Total: {total} faces, Avg: {total/count:.2f} per image")
    print(f"Processed {count} images")


if __name__ == "__main__":
    main()
