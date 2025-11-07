import os
import cv2
import urllib.request

_face_net = None
_model_downloaded = False

def download_models():
    """OpenCV DNN용 Caffe 모델 다운로드"""
    global _model_downloaded
    if _model_downloaded:
        return

    script_dir = os.path.dirname(os.path.abspath(__file__))

    prototxt_path = os.path.join(script_dir, 'deploy.prototxt')
    caffemodel_path = os.path.join(script_dir, 'res10_300x300_ssd_iter_140000.caffemodel')

    if not os.path.exists(prototxt_path):
        url = 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt'
        urllib.request.urlretrieve(url, prototxt_path)

    if not os.path.exists(caffemodel_path):
        url = 'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel'
        urllib.request.urlretrieve(url, caffemodel_path)

    _model_downloaded = True
    return prototxt_path, caffemodel_path

def get_face_detector():
    """OpenCV DNN Face Detector 로드"""
    global _face_net
    if _face_net is None:
        prototxt, caffemodel = download_models()
        _face_net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
    return _face_net

def detect_faces_yolo(image_path, output_dir, conf_threshold=0.5):
    """
    OpenCV DNN으로 얼굴 감지 (Caffe SSD)
    """
    net = get_face_detector()
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    face_count = 0
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence < conf_threshold:
            continue

        face_count += 1
        box = detections[0, 0, i, 3:7] * [w, h, w, h]
        x1, y1, x2, y2 = box.astype(int)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(img, f'Face {face_count} ({confidence:.2f})',
                   (x1, y1-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, filename.replace('.png', '_yolo_face.png'))
    cv2.imwrite(output_path, img)

    return face_count


def process_all_images(conf_threshold=0.5):
    """
    전체 이미지 처리
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    dataset_path = os.path.join(project_root, 'human detection dataset', '1')
    output_dir = os.path.join(script_dir, 'results')
    os.makedirs(output_dir, exist_ok=True)

    all_images = [f for f in os.listdir(dataset_path)
                  if f.endswith(('.png', '.jpg', '.jpeg'))]
    all_images.sort(key=lambda x: int(x.split('.')[0]) if x.split('.')[0].isdigit() else 0)

    for img_file in all_images:
        img_path = os.path.join(dataset_path, img_file)
        detect_faces_yolo(img_path, output_dir, conf_threshold)


def main():
    """메인 실행"""
    process_all_images(conf_threshold=0.5)


if __name__ == "__main__":
    main()
