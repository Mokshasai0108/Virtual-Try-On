"""
Virtual Eyewear Try-On  —  Orchestrator  v3

PIPELINE CHANGE FROM v1/v2:
  OLD:  face → overlay → diffusion.generate(overlay, mask)
        = "clean up this sticker" mode

  NEW:  face → alignment (for mask + frame_type only)
             → diffusion.generate(CLEAN_FACE, mask, eyewear_ref)
        = "draw glasses on this face" mode

  The geometric overlay is now only used as a visual PREVIEW.
  The diffusion model receives:
    1. Original clean face (init_image)
    2. Eye region mask
    3. Eyewear PNG as IP-Adapter conditioning (what glasses look like)
  and regenerates the eye region from scratch with the glasses grown in.
"""

import logging, time
from typing import Optional, Union

import numpy as np
from PIL import Image

from face_processor     import FaceProcessor
from eyewear_aligner    import EyewearAligner
from diffusion_pipeline import DiffusionTryOn

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")


class EyewearTryOnSystem:
    def __init__(
        self,
        use_diffusion:   bool  = True,
        lora_scale:      float = 0.7,
        num_steps:       int   = 30,
        guidance_scale:  float = 7.5,
        seed:            int   = 42,
        inpaint_strength:float = 0.98,
        shadow_strength: float = 0.30,
    ):
        logger.info("Initialising EyewearTryOnSystem v3 …")
        self.face_proc = FaceProcessor(refine_landmarks=True)
        self.aligner   = EyewearAligner(shadow_strength=shadow_strength)
        self.diffusion = DiffusionTryOn(
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            inpaint_strength=inpaint_strength,
        ) if use_diffusion else None
        logger.info("System ready ✓")

    def run(
        self,
        face_input:    Union[str, Image.Image],
        eyewear_input: Union[str, Image.Image],
        output_path:   Optional[str] = None,
        use_diffusion: Optional[bool] = None,
        scale_factor:  float = 1.0,
        v_offset:      float = 0.0,
    ) -> Image.Image:

        t0 = time.time()
        face_img    = Image.open(face_input)    if isinstance(face_input,    str) else face_input
        eyewear_img = Image.open(eyewear_input) if isinstance(eyewear_input, str) else eyewear_input
        face_img    = face_img.convert("RGB")
        eyewear_img = eyewear_img.convert("RGBA")

        # Step 1: landmarks
        alignment = self.face_proc.process(face_img)
        if alignment is None:
            logger.error("No face detected")
            return face_img

        frame_type = self.aligner.compute_frame_type(eyewear_img)
        logger.info(f"Frame type: {frame_type}")

        # Step 2: geometric overlay (PREVIEW ONLY in diffusion mode)
        composited, _ = self.aligner.align(
            face_img, eyewear_img, alignment,
            scale_factor=scale_factor, v_offset_factor=v_offset,
        )

        # Step 3: mask (always based on face landmarks)
        mask = self.face_proc.generate_mask(alignment, dilation=1.35, blur_radius=18)

        # Step 4: decide mode
        _use_diff = use_diffusion if use_diffusion is not None else (self.diffusion is not None)

        if _use_diff and self.diffusion is not None:
            logger.info("Running diffusion try-on (proper inpainting) …")
            result = self.diffusion.generate(
                face_image=face_img,        # ← CLEAN FACE (not the overlay)
                mask_image=mask,
                eyewear_image=eyewear_img,  # ← used as IP-Adapter reference
                frame_type=frame_type,
            )
        else:
            logger.info("Diffusion skipped — returning geometric preview")
            result = composited.convert("RGB").resize((512, 512), Image.LANCZOS)

        logger.info(f"Done in {time.time()-t0:.1f}s")

        if output_path:
            result.save(output_path)
        return result

    def get_geometric_preview(
        self,
        face_input:    Union[str, Image.Image],
        eyewear_input: Union[str, Image.Image],
        scale_factor:  float = 1.0,
        v_offset:      float = 0.0,
    ) -> Image.Image:
        return self.run(face_input, eyewear_input,
                        use_diffusion=False,
                        scale_factor=scale_factor, v_offset=v_offset)

    def close(self):
        self.face_proc.close()


if __name__ == "__main__":
    import argparse, sys
    p = argparse.ArgumentParser(description="Virtual Eyewear Try-On v3")
    p.add_argument("--face",     required=True)
    p.add_argument("--eyewear",  required=True)
    p.add_argument("--output",   default="output.png")
    p.add_argument("--no-diffusion", action="store_true")
    p.add_argument("--steps",    type=int,   default=30)
    p.add_argument("--strength", type=float, default=0.98)
    p.add_argument("--seed",     type=int,   default=42)
    p.add_argument("--scale",    type=float, default=1.0)
    p.add_argument("--v-offset", type=float, default=0.0)
    a = p.parse_args()

    sys = EyewearTryOnSystem(
        use_diffusion=not a.no_diffusion,
        num_steps=a.steps, seed=a.seed, inpaint_strength=a.strength,
    )
    result = sys.run(a.face, a.eyewear, output_path=a.output,
                     scale_factor=a.scale, v_offset=a.v_offset)
    print(f"✓ Saved: {a.output}")
    sys.close()
