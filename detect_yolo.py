"""
YOLO Human Detection - 전체 데이터셋 처리
"""

import os
import cv2
from ultralytics import YOLO

def detect_humans_yolo(model, image_path, output_dir, conf_threshold=0.5):
    """
    YOLO로 사람 감지

    Args:
        model: YOLO 모델
        image_path: 이미지 경로
        output_dir: 결과 저장 폴더
        conf_threshold: 신뢰도 임계값
    """
    # 예측
    results = model(image_path, conf=conf_threshold, verbose=False)

    # 원본 이미지 읽기
    img = cv2.imread(image_path)

    person_count = 0

    for r in results:
        boxes = r.boxes

        for box in boxes:
            # class 0 = person
            if int(box.cls[0]) == 0:
                person_count += 1

                # 박스 좌표
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                # 빨간색 박스 그리기
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(img, f'Person {person_count} ({conf:.2f})',
                           (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 결과 저장
    filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, filename.replace('.png', '_yolo.png'))
    cv2.imwrite(output_path, img)

    return person_count


def process_all_images(model_path=None, conf_threshold=0.5):
    """
    전체 이미지 처리
    """
    # 모델 로드
    if model_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'human_detection_yolo.pt')

    if not os.path.exists(model_path):
        model = YOLO('yolov8n.pt')
    else:
        model = YOLO(model_path)

    # 데이터셋 경로
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    dataset_path = os.path.join(project_root, 'human detection dataset', '1')
    output_dir = os.path.join(script_dir, 'results')
    os.makedirs(output_dir, exist_ok=True)

    # 이미지 목록
    all_images = [f for f in os.listdir(dataset_path)
                  if f.endswith(('.png', '.jpg', '.jpeg'))]
    all_images.sort(key=lambda x: int(x.split('.')[0]) if x.split('.')[0].isdigit() else 0)

    # 이미지 처리
    for img_file in all_images:
        img_path = os.path.join(dataset_path, img_file)
        detect_humans_yolo(model, img_path, output_dir, conf_threshold)


def main():
    """메인 실행"""
    try:
        from ultralytics import YOLO
    except ImportError:
        return

    process_all_images(conf_threshold=0.5)


if __name__ == "__main__":
    main()
