import os
import cv2

from detector import detect_persons, load_class_names, load_yolo_net
from visualizer import draw_persons, save_results


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))

    names_path = os.path.join(base_dir, "coco.names")
    cfg_path = os.path.join(base_dir, "yolov3.cfg")
    weights_path = os.path.join(base_dir, "yolov3.weights")

    image_path = os.path.join(base_dir, "KakaoTalk_20261207_225911953.jpg")
    output_image_path = os.path.join(base_dir, "result_yolo.jpg")
    summary_txt_path = os.path.join(base_dir, "detection_summary.txt")

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"원본 이미지를 불러올 수 없습니다: {image_path}")

    classes = load_class_names(names_path)
    net = load_yolo_net(cfg_path, weights_path)

    persons = detect_persons(
        img=img,
        net=net,
        classes=classes,
        conf_threshold=0.3,
        nms_threshold=0.4,
    )

    print(f"탐지된 사람 수: {len(persons)}명")
    for idx, person in enumerate(persons, start=1):
        print(f"  #{idx}: {person}")

    result_img = draw_persons(img, persons)
    save_results(
        result_img=result_img,
        persons=persons,
        output_image_path=output_image_path,
        summary_txt_path=summary_txt_path,
    )
    print(f"결과 이미지 저장 완료: {output_image_path}")
    print(f"요약 파일 저장 완료: {summary_txt_path}")


if __name__ == "__main__":
    main()