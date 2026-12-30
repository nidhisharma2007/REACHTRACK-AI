"""Draws the plain "Desk Only" workspace: a calm backdrop and a wooden desk, nothing else."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H, EDGE = 1280, 720, int(720 * 0.56)

wall = np.linspace((46, 30, 22), (70, 48, 36), EDGE)          # BGR, soft navy
image = np.zeros((H, W, 3), np.float32)
image[:EDGE] = wall[:, None, :]

wood = cv2.imread(str(ROOT / "assets" / "wood.jpg"))
wood = cv2.resize(wood, (900, 900))
wood = np.tile(wood, (1, 2, 1))
depth = H - EDGE
# The desk gets wider towards you.
source = np.float32([[0, 0], [1800, 0], [1800, 900], [0, 900]])
target = np.float32([[-60, 0], [W + 60, 0], [W + 420, depth], [-420, depth]])
top = cv2.warpPerspective(wood, cv2.getPerspectiveTransform(source, target), (W, depth),
                          borderMode=cv2.BORDER_REFLECT).astype(np.float32)
top *= np.linspace(0.72, 1.05, depth)[:, None, None]
image[EDGE:] = top
image[EDGE:EDGE + 4] *= 0.55
image[EDGE - 14:EDGE] *= np.linspace(1.0, 0.75, 14)[:, None, None]
cv2.imwrite(str(ROOT / "workspaces" / "desk_only.jpg"), np.clip(image, 0, 255).astype(np.uint8),
            [cv2.IMWRITE_JPEG_QUALITY, 92])
