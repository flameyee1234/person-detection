import os
import cv2
import numpy as np


def draw_persons(img: np.ndarray, persons: list[dict]) -> np.ndarray:
    
    result_img = img.copy()
    box_color = (0, 255, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    
    summary_text = f"Person Count: {len(persons)}"
    cv2.putText(result_img, summary_text, (20, 45), font, 1.2, (0, 0, 255), 3)

    for idx, person in enumerate(persons, start=1):
        x, y, w, h = person["box"]
        conf = person["confidence"]
        label = f"person #{idx} ({conf:.2f})"

        cv2.rectangle(result_img, (x, y), (x + w, y + h), box_color, 2)
        text_y = max(y - 10, 20)
        cv2.putText(result_img, label, (x, text_y), font, 0.65, box_color, 2)

    return result_img


def save_results(
    result_img: np.ndarray,
    persons: list[dict],
    output_image_path: str,
    summary_txt_path: str | None = None,
) -> None:
    
    os.makedirs(os.path.dirname(os.path.abspath(output_image_path)), exist_ok=True)
    ok = cv2.imwrite(output_image_path, result_img)
    if not ok:
        raise IOError(f"결과 이미지를 저장하지 못했습니다: {output_image_path}")

    if summary_txt_path:
        with open(summary_txt_path, "w", encoding="utf-8") as f:
            f.write(f"총 탐지 인원(person): {len(persons)}명\n")
            for idx, person in enumerate(persons, start=1):
                x, y, w, h = person["box"]
                f.write(
                    f"- #{idx}: confidence={person['confidence']:.2f}, "
                    f"box=(x={x}, y={y}, w={w}, h={h})\n"
                )