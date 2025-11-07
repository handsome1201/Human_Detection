import cv2
import os
import numpy as np

def non_max_suppression_weighted(boxes, weights, overlapThresh=0.3):
    """가중치 기반 NMS - 신뢰도 높은 박스 우선"""
    if len(boxes) == 0:
        return [], []

    if boxes.dtype.kind == "i":
        boxes = boxes.astype("float")

    pick = []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]

    area = (x2 - x1 + 1) * (y2 - y1 + 1)

    if weights is not None and len(weights) > 0:
        idxs = np.argsort(weights)
    else:
        idxs = np.argsort(area)

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w * h) / area[idxs[:last]]

        idxs = np.delete(idxs, np.concatenate(([last],
            np.where(overlap > overlapThresh)[0])))

    return boxes[pick].astype("int"), [weights[i] if weights is not None else 1.0 for i in pick]


def check_skin_color(image, box):
    """박스 내부에 피부색이 있는지 확인"""
    x, y, w, h = box
    roi = image[y:y+h, x:x+w]
    if roi.size == 0:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    lower_skin1 = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin1 = np.array([20, 255, 255], dtype=np.uint8)
    lower_skin2 = np.array([0, 10, 60], dtype=np.uint8)
    upper_skin2 = np.array([25, 150, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
    mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
    mask = cv2.bitwise_or(mask1, mask2)

    skin_ratio = np.sum(mask > 0) / (w * h)
    return skin_ratio > 0.05


def check_edge_complexity(image, box):
    """박스 내부의 윤곽선 복잡도 확인"""
    x, y, w, h = box
    roi = image[y:y+h, x:x+w]
    if roi.size == 0:
        return False

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = np.sum(edges > 0) / (w * h)
    return 0.03 < edge_ratio < 0.30


def check_uniform_color(image, box):
    """단일 색상 객체인지 확인"""
    x, y, w, h = box
    roi = image[y:y+h, x:x+w]
    if roi.size == 0:
        return False

    std_dev = np.std(roi, axis=(0, 1))
    mean_std = np.mean(std_dev)
    return mean_std > 15


def is_edge_box(image_shape, box, edge_threshold=0.15):
    """이미지 가장자리에 있는 박스인지 확인"""
    height, width = image_shape[:2]
    x, y, w, h = box
    center_x = x + w // 2
    center_y = y + h // 2
    edge_margin_x = width * edge_threshold
    edge_margin_y = height * edge_threshold

    if (center_x < edge_margin_x or center_x > width - edge_margin_x or
        center_y < edge_margin_y or center_y > height - edge_margin_y):
        return True
    return False


def filter_boxes_advanced(image, boxes, weights):
    """고급 필터링"""
    filtered_boxes = []
    filtered_weights = []

    for i, (box, weight) in enumerate(zip(boxes, weights)):
        x, y, w, h = box

        # 종횡비
        aspect_ratio = h / (w + 1e-5)
        if not (0.8 <= aspect_ratio <= 5.0):
            continue

        # 최소 크기
        if w < 25 or h < 50:
            continue

        # 피부색 검사 (필수)
        has_skin = check_skin_color(image, box)
        if not has_skin:
            continue

        # 윤곽 복잡도
        has_complex_edges = check_edge_complexity(image, box)

        # 색상 다양성
        has_varied_colors = check_uniform_color(image, box)

        # 가장자리
        is_edge = is_edge_box(image.shape, box)

        # 점수 계산
        score = 3  # 피부색 기본 3점
        if has_complex_edges:
            score += 2
        if has_varied_colors:
            score += 2
        if not is_edge:
            score += 1

        # 점수 5 이상만 통과
        if score >= 5:
            filtered_boxes.append(box)
            filtered_weights.append(score)

    return np.array(filtered_boxes) if len(filtered_boxes) > 0 else np.array([]), filtered_weights


def detect_humans(image_path):
    """
    Human Detection - 최고 성능 버전
    HOG + SVM + 피부색/윤곽/색상 필터링
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return 0

    original = image.copy()

    # HOG Descriptor
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    all_boxes = []
    all_weights = []

    # HOG 기본
    boxes1, weights1 = hog.detectMultiScale(
        image,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
        hitThreshold=-0.3,
        useMeanshiftGrouping=False
    )

    if len(boxes1) > 0:
        all_boxes.extend(boxes1)
        all_weights.extend(weights1)

    # HOG 세밀
    boxes2, weights2 = hog.detectMultiScale(
        image,
        winStride=(4, 4),
        padding=(8, 8),
        scale=1.03,
        hitThreshold=-0.4,
        useMeanshiftGrouping=False
    )

    if len(boxes2) > 0:
        all_boxes.extend(boxes2)
        all_weights.extend(weights2)

    print(f"   Total candidates: {len(all_boxes)}")

    if len(all_boxes) == 0:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, 'results')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, os.path.basename(image_path).replace('.png', '_detected.png'))
        cv2.imwrite(output_path, original)
        return 0

    # NMS
    all_boxes = np.array(all_boxes)
    all_weights = np.array(all_weights)
    boxes_nms, weights_nms = non_max_suppression_weighted(all_boxes, all_weights, 0.3)
    print(f"   After NMS: {len(boxes_nms)}")

    # 고급 필터링
    final_boxes, final_weights = filter_boxes_advanced(image, boxes_nms, weights_nms)
    print(f"   After filtering: {len(final_boxes)}")

    # 그리기
    for i, (x, y, w, h) in enumerate(final_boxes):
        cv2.rectangle(original, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(original, f'Person {i+1}', (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 저장
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, 'results')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, os.path.basename(image_path).replace('.png', '_detected.png'))
    cv2.imwrite(output_path, original)

    print(f"[OK] {os.path.basename(image_path)}: {len(final_boxes)} detected\n")

    return len(final_boxes)


def main():
    print("=" * 60)
    print("Human Detection - Best Traditional Method")
    print("HOG + SVM + Skin/Edge/Color Filtering")
    print("=" * 60)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    dataset_path = os.path.join(project_root, 'human detection dataset', '1')

    # 폴더의 모든 이미지 파일 가져오기
    all_files = os.listdir(dataset_path)
    image_files = [f for f in all_files if f.endswith(('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'))]
    image_files.sort(key=lambda x: int(x.split('.')[0]) if x.split('.')[0].isdigit() else 0)

    total = 0
    count = 0

    print(f"\nProcessing {len(image_files)} images...\n")

    for filename in image_files:
        image_path = os.path.join(dataset_path, filename)
        if not os.path.exists(image_path):
            continue

        print(f"Processing: {filename}")
        detections = detect_humans(image_path)
        total += detections
        count += 1

    print("=" * 60)
    print(f"Total: {total} detections, Avg: {total/count:.2f} per image")
    print(f"Processed {count} images")
    print("=" * 60)


if __name__ == "__main__":
    main()
