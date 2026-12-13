import os
import cv2
import numpy as np


def load_class_names(names_path: str) -> list[str]:
    
    with open(names_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def load_yolo_net(cfg_path: str, weights_path: str) -> cv2.dnn.Net:
    
    for path, label in [(cfg_path, "cfg"), (weights_path, "weights")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} 파일을 찾을 수 없습니다: {path}")

    if hasattr(cv2.dnn, "readNetFromDarknet"):
        net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
    else:
        net = cv2.dnn.readNet(weights_path, cfg_path)

    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def get_output_layer_names(net: cv2.dnn.Net) -> list[str]:
    
    layer_names = net.getLayerNames()
    unconnected = net.getUnconnectedOutLayers()
    return [layer_names[int(idx) - 1] for idx in np.array(unconnected).flatten()]


def detect_persons(
    img: np.ndarray,
    net: cv2.dnn.Net,
    classes: list[str],
    conf_threshold: float = 0.3,
    nms_threshold: float = 0.4,
    input_size: tuple[int, int] = (416, 416),
) -> list[dict]:
    
    height, width = img.shape[:2]
    target_class_id = classes.index("person") if "person" in classes else 0

    blob = cv2.dnn.blobFromImage(
        img,
        scalefactor=1 / 255.0,
        size=input_size,
        mean=(0, 0, 0),
        swapRB=True,
        crop=False,
    )
    net.setInput(blob)
    outputs = net.forward(get_output_layer_names(net))

    boxes: list[list[int]] = []
    confidences: list[float] = []

    for out in outputs:
        for detection in out:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if class_id == target_class_id and confidence > conf_threshold:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = max(0, int(center_x - w / 2))
                y = max(0, int(center_y - h / 2))
                w = min(w, width - x)
                h = min(h, height - y)

                boxes.append([x, y, w, h])
                confidences.append(confidence)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
    if len(indices) == 0:
        return []

    persons: list[dict] = []
    for i in np.array(indices).flatten():
        idx = int(i)
        x, y, w, h = boxes[idx]
        persons.append(
            {
                "label": "person",
                "confidence": round(confidences[idx], 4),
                "box": [x, y, w, h],
            }
        )
    return persons