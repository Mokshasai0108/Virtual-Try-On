"""
Face Processing Module
Handles MediaPipe face mesh extraction, landmark detection,
geometric alignment, and mask generation for eyewear try-on.
"""

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFilter
from dataclasses import dataclass
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)

# MediaPipe landmark indices for eye region
LEFT_EYE_INDICES = [
    33, 7, 163, 144, 145, 153, 154, 155, 133,
    173, 157, 158, 159, 160, 161, 246
]
RIGHT_EYE_INDICES = [
    362, 382, 381, 380, 374, 373, 390, 249, 263,
    466, 388, 387, 386, 385, 384, 398
]
NOSE_BRIDGE_INDICES = [168, 6, 197, 195, 5]
LEFT_EYE_CORNER  = 33
RIGHT_EYE_CORNER = 263
LEFT_PUPIL       = 468   # requires refine_landmarks=True
RIGHT_PUPIL      = 473

# Expanded mask region landmarks
EYE_MASK_REGION = (
    LEFT_EYE_INDICES + RIGHT_EYE_INDICES + NOSE_BRIDGE_INDICES +
    [70, 63, 105, 66, 107,  # left brow
     336, 296, 334, 293, 300]  # right brow
)


@dataclass
class FaceAlignment:
    """Stores computed alignment parameters for eyewear placement."""
    eye_center: Tuple[float, float]      # midpoint between pupils
    eye_distance: float                   # inter-pupil distance (px)
    rotation_angle: float                 # head tilt in degrees
    left_eye_center: Tuple[float, float]
    right_eye_center: Tuple[float, float]
    nose_bridge_top: Tuple[float, float]
    face_bbox: Tuple[int, int, int, int]  # x,y,w,h
    image_size: Tuple[int, int]           # W, H


class FaceProcessor:
    """
    Extracts facial landmarks using MediaPipe and computes
    geometric alignment parameters for realistic eyewear placement.
    """

    def __init__(self, refine_landmarks: bool = True):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.refine = refine_landmarks
        logger.info("FaceProcessor initialised with MediaPipe FaceMesh")

    def _to_px(self, lm, w: int, h: int) -> Tuple[float, float]:
        return lm.x * w, lm.y * h

    def process(self, image: Image.Image) -> Optional[FaceAlignment]:
        """
        Run face mesh on a PIL image and return FaceAlignment.
        Returns None if no face is detected.
        """
        img_rgb = np.array(image.convert("RGB"))
        h, w = img_rgb.shape[:2]

        results = self.face_mesh.process(img_rgb)
        if not results.multi_face_landmarks:
            logger.warning("No face detected in image")
            return None

        lms = results.multi_face_landmarks[0].landmark

        # --- Pupil / eye centres ---
        if self.refine and len(lms) > RIGHT_PUPIL:
            lx, ly = self._to_px(lms[LEFT_PUPIL],  w, h)
            rx, ry = self._to_px(lms[RIGHT_PUPIL], w, h)
        else:
            # Fallback: average corner landmarks
            lx = np.mean([lms[i].x for i in LEFT_EYE_INDICES])  * w
            ly = np.mean([lms[i].y for i in LEFT_EYE_INDICES])  * h
            rx = np.mean([lms[i].x for i in RIGHT_EYE_INDICES]) * w
            ry = np.mean([lms[i].y for i in RIGHT_EYE_INDICES]) * h

        eye_center  = ((lx + rx) / 2, (ly + ry) / 2)
        eye_dist    = np.hypot(rx - lx, ry - ly)
        rot_angle   = np.degrees(np.arctan2(ry - ly, rx - lx))

        # --- Nose bridge top ---
        nb_x = np.mean([lms[i].x for i in NOSE_BRIDGE_INDICES]) * w
        nb_y = np.mean([lms[i].y for i in NOSE_BRIDGE_INDICES]) * h
        
        # Safety constraint: Nose bridge should not be significantly lower than eyes
        # If it is, fallback to eye midpoint Y
        if nb_y > eye_center[1] + (eye_dist * 0.2):
             logger.warning("Nose bridge detected too low — using eye center fallback")
             nb_y = eye_center[1] - (eye_dist * 0.05) # slight upward shift from pupil line

        # --- Face bounding box ---
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        x0, x1 = int(min(xs)), int(max(xs))
        y0, y1 = int(min(ys)), int(max(ys))

        return FaceAlignment(
            eye_center=eye_center,
            eye_distance=eye_dist,
            rotation_angle=rot_angle,
            left_eye_center=(lx, ly),
            right_eye_center=(rx, ry),
            nose_bridge_top=(nb_x, nb_y),
            face_bbox=(x0, y0, x1 - x0, y1 - y0),
            image_size=(w, h),
        )

    def generate_mask(
        self,
        alignment: FaceAlignment,
        dilation: float = 1.4,
        blur_radius: int = 15,
    ) -> Image.Image:
        """
        Generate a soft binary mask covering the eye + nose-bridge region.
        dilation: multiplier to expand the ellipse beyond the eye span.
        """
        W, H = alignment.image_size
        mask = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(mask)

        lx, ly = alignment.left_eye_center
        rx, ry = alignment.right_eye_center
        eye_d  = alignment.eye_distance
        cx, cy = alignment.eye_center

        # Half-widths and heights of the mask ellipse
        half_w = (eye_d * dilation)
        half_h = eye_d * 0.55 * dilation

        # Rotated ellipse via affine transform approach:
        # Build a wider rectangle, rotate, then paste
        ellipse_w = int(half_w * 2)
        ellipse_h = int(half_h * 2)
        tmp = Image.new("L", (ellipse_w * 2, ellipse_h * 2), 0)
        tmp_draw = ImageDraw.Draw(tmp)
        tmp_draw.ellipse(
            [ellipse_w // 2, ellipse_h // 2,
             ellipse_w + ellipse_w // 2, ellipse_h + ellipse_h // 2],
            fill=255,
        )
        tmp = tmp.rotate(-alignment.rotation_angle, expand=False)
        paste_x = int(cx - ellipse_w)
        paste_y = int(cy - ellipse_h)
        mask.paste(tmp, (paste_x, paste_y), tmp)

        # Soften edges
        mask = mask.filter(ImageFilter.GaussianBlur(blur_radius))
        return mask

    def close(self):
        self.face_mesh.close()
