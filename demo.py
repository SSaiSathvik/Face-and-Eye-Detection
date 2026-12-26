"""Compare the same photograph at two resolutions, without a webcam."""
from pathlib import Path

import cv2
from skimage.data import astronaut

from detect import Detector, process, write_image


def example(size):
    bgr = cv2.cvtColor(astronaut(), cv2.COLOR_RGB2BGR)
    return cv2.resize(bgr, (size, size))


if __name__ == "__main__":
    detector = Detector()
    for size in (400, 512):
        result, boxes = process(detector, example(size))
        path = Path(f"output/astronaut-{size}.jpg")
        write_image(path, result)
        print(path, [label for label, *_ in boxes])
