"""
Eyewear Alignment Module
Geometrically aligns a catalogue eyewear image onto a face
based on FaceAlignment parameters — BEFORE diffusion inpainting.

This ensures glasses are placed accurately (correct scale, rotation,
position) rather than letting the diffusion model hallucinate placement.
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from typing import Tuple, Optional
import logging

from face_processor import FaceAlignment

logger = logging.getLogger(__name__)


class EyewearAligner:
    """
    Aligns a transparent-background eyewear PNG onto a face image
    using computed geometric parameters.

    Steps:
      1. Detect eyewear bridge + temple span in the eyewear image
      2. Compute scale: target_eye_distance / eyewear_span
      3. Rotate to match head tilt
      4. Translate to align bridge with nose bridge
      5. Composite with alpha blending + shadow
    """

    def __init__(
        self,
        shadow_strength: float = 0.35,
        edge_blend_px:   int   = 4,
    ):
        self.shadow_strength = shadow_strength
        self.edge_blend_px   = edge_blend_px

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _load_eyewear(self, path_or_image) -> Image.Image:
        if isinstance(path_or_image, Image.Image):
            return path_or_image.convert("RGBA")
        return Image.open(path_or_image).convert("RGBA")

    def _detect_eyewear_span(self, eyewear: Image.Image) -> Tuple[float, float, float]:
        """
        Returns (span_px, bridge_x, bridge_y) where:
          span_px  = horizontal pixel distance between lens centres
          bridge_x = x of nose-bridge midpoint in eyewear image
          bridge_y = y of nose-bridge midpoint in eyewear image
        Uses alpha channel to find the two main lens blobs.
        """
        alpha = np.array(eyewear)[:, :, 3]
        _, binary = cv2.threshold(alpha, 30, 255, cv2.THRESH_BINARY)

        # Find connected components (lenses)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )

        # Filter small noise
        min_area = binary.shape[0] * binary.shape[1] * 0.01
        valid = [(i, stats[i], centroids[i])
                 for i in range(1, num_labels)
                 if stats[i, cv2.CC_STAT_AREA] > min_area]

        if len(valid) < 2:
            # Fallback: treat part of image width as span
            w, h = eyewear.size
            return float(w * 0.5), w / 2.0, h * 0.4

        # Sort by x centroid, take leftmost and rightmost
        valid.sort(key=lambda v: v[2][0])
        left_cx,  left_cy  = valid[0][2]
        right_cx, right_cy = valid[-1][2]

        span     = right_cx - left_cx
        bridge_x = (left_cx + right_cx) / 2.0
        bridge_y = (left_cy + right_cy) / 2.0
        return span, bridge_x, bridge_y

    def _add_shadow(self, eyewear_rgba: Image.Image) -> Image.Image:
        """Add a subtle drop shadow beneath the glasses."""
        shadow = eyewear_rgba.split()[3]          # alpha channel
        shadow = shadow.filter(ImageFilter.GaussianBlur(6))
        shadow_img = Image.new("RGBA", eyewear_rgba.size, (0, 0, 0, 0))
        shadow_layer = Image.new("RGBA", eyewear_rgba.size, (20, 20, 20, int(255 * self.shadow_strength)))
        shadow_img.paste(shadow_layer, mask=shadow)
        # Shift shadow slightly down
        offset_shadow = Image.new("RGBA", eyewear_rgba.size, (0, 0, 0, 0))
        offset_shadow.paste(shadow_img, (2, 4))
        # Composite: shadow behind glasses
        result = Image.alpha_composite(offset_shadow, eyewear_rgba)
        return result

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def align(
        self,
        face_image:   Image.Image,
        eyewear_path,
        alignment:    FaceAlignment,
        scale_factor: float = 1.0,
        v_offset_factor: float = 0.0,
    ) -> Tuple[Image.Image, Image.Image]:
        """
        Returns:
          composited_image : face with glasses overlaid (PIL RGBA)
          aligned_eyewear  : the transformed eyewear PNG (same size as face)
        """
        face_rgba = face_image.convert("RGBA")
        eyewear   = self._load_eyewear(eyewear_path)
        W, H      = face_rgba.size

        # 1. Measure eyewear geometry
        span_px, bx, by = self._detect_eyewear_span(eyewear)
        ew_w, ew_h = eyewear.size

        # 2. Compute scale so eyewear span matches inter-pupil distance
        target_span = alignment.eye_distance * scale_factor
        if span_px < 1:
            span_px = max(ew_w * 0.6, 1)
        scale = target_span / span_px

        new_w = max(int(ew_w * scale), 1)
        new_h = max(int(ew_h * scale), 1)
        eyewear_scaled = eyewear.resize((new_w, new_h), Image.LANCZOS)

        # Recompute bridge position in scaled image
        bx_s = bx * scale
        by_s = by * scale

        # 3. Rotate to match head tilt
        angle = -alignment.rotation_angle   # PIL rotates counter-clockwise
        eyewear_rotated = eyewear_scaled.rotate(
            angle, resample=Image.BICUBIC, expand=True, fillcolor=(0, 0, 0, 0)
        )
        rw, rh = eyewear_rotated.size

        # After rotation the bridge point shifts — approximate with centre
        # (exact rotation of the bridge point)
        rad   = np.radians(-angle)
        cx_s, cy_s = new_w / 2, new_h / 2
        bx_r = cx_s + (bx_s - cx_s) * np.cos(rad) - (by_s - cy_s) * np.sin(rad)
        by_r = cy_s + (bx_s - cx_s) * np.sin(rad) + (by_s - cy_s) * np.cos(rad)
        # Adjust for expand=True offset
        bx_r += (rw - new_w) / 2
        by_r += (rh - new_h) / 2

        # 4. Add shadow
        eyewear_final = self._add_shadow(eyewear_rotated)

        # 5. Compute paste position so bridge aligns with nose bridge top
        target_x, target_y = alignment.nose_bridge_top
        
        # Apply manual vertical offset (relative to eye distance)
        y_shift = alignment.eye_distance * v_offset_factor
        
        paste_x = int(target_x - bx_r)
        paste_y = int(target_y - by_r + y_shift)

        # 6. Composite onto face
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        canvas.paste(eyewear_final, (paste_x, paste_y), eyewear_final)

        # Soften edges slightly for blending
        canvas_arr = np.array(canvas, dtype=np.float32)
        alpha_ch   = canvas_arr[:, :, 3]
        alpha_ch   = cv2.GaussianBlur(alpha_ch, (self.edge_blend_px * 2 + 1,
                                                   self.edge_blend_px * 2 + 1), 0)
        canvas_arr[:, :, 3] = alpha_ch
        canvas = Image.fromarray(np.clip(canvas_arr, 0, 255).astype(np.uint8))

        composited = Image.alpha_composite(face_rgba, canvas)
        return composited, canvas

    def compute_frame_type(self, eyewear: Image.Image) -> str:
        """
        Heuristic: classify glasses frame type from aspect ratio
        for use in the diffusion prompt.
        """
        alpha   = np.array(eyewear.convert("RGBA"))[:, :, 3]
        rows    = np.any(alpha > 30, axis=1)
        cols    = np.any(alpha > 30, axis=0)
        h_span  = np.sum(rows)
        w_span  = np.sum(cols)
        ratio   = w_span / max(h_span, 1)
        if ratio > 4.5:
            return "slim rectangular"
        elif ratio > 3.0:
            return "rectangular"
        elif ratio > 2.0:
            return "round"
        else:
            return "oversized square"
