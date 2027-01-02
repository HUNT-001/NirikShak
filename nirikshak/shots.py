"""Small JPEG of every inspected board, so the dashboard can show any recent one again. Old ones are dropped."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class Shots:
    def __init__(self, folder: str | Path, keep: int = 300) -> None:
        self.folder, self.keep = Path(folder), keep
        self.folder.mkdir(parents=True, exist_ok=True)

    def save(self, row_id: int, img: np.ndarray | None) -> None:
        if img is None or not img.size:
            return
        cv2.imwrite(str(self.path(row_id)), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.path(row_id - self.keep).unlink(missing_ok=True)

    def path(self, row_id: int) -> Path:
        return self.folder / f"{row_id}.jpg"
