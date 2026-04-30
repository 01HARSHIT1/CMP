from dataclasses import dataclass

import cv2
import numpy as np
from controlnet_aux import OpenposeDetector
from PIL import Image
from transformers import pipeline


@dataclass
class ControlImageProcessor:
    _openpose: OpenposeDetector | None = None
    _depth_pipe: object | None = None

    def canny(self, image: Image.Image, low_threshold: int = 100, high_threshold: int = 200) -> Image.Image:
        cv_image = np.array(image.convert("RGB"))
        edges = cv2.Canny(cv_image, low_threshold, high_threshold)
        stacked = np.stack([edges, edges, edges], axis=2)
        return Image.fromarray(stacked)

    def openpose(self, image: Image.Image) -> Image.Image:
        if self._openpose is None:
            self._openpose = OpenposeDetector.from_pretrained("lllyasviel/ControlNet")
        return self._openpose(image)

    def depth(self, image: Image.Image) -> Image.Image:
        if self._depth_pipe is None:
            self._depth_pipe = pipeline(task="depth-estimation", model="Intel/dpt-hybrid-midas")
        output = self._depth_pipe(image)
        depth = output["depth"].convert("RGB")
        return depth

    def preprocess(self, image: Image.Image, mode: str) -> Image.Image:
        mode = mode.lower()
        if mode == "canny":
            return self.canny(image)
        if mode == "openpose":
            return self.openpose(image)
        if mode == "depth":
            return self.depth(image)
        raise ValueError(f"Unsupported control mode: {mode}")
