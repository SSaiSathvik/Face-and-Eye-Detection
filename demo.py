"""Compare the same portrait at two resolutions, without a webcam."""
from pathlib import Path

import cv2


from detect import Detector, process, write_image


def example(size):
    path = Path(__file__).parent / "examples" / "portrait.jpg"
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.resize(bgr, (size, size))


if __name__ == "__main__":
    detector = Detector()
    for size in (400, 320):
        result, boxes = process(detector, example(size))
        path = Path(f"output/portrait-{size}.jpg")
        write_image(path, result)
        print(path, [label for label, *_ in boxes])
