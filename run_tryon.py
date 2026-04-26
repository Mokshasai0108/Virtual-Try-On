"""
run_tryon.py  — v4  SINGLE FILE, fully self-contained
Run:  python run_tryon.py

Root cause of 'tuple object has no attribute shape':
  MediaPipe >= 0.10 removed mp.solutions entirely.
  The old code did mp.solutions.face_mesh.FaceMesh() → AttributeError
  which Gradio caught and displayed as the confusing tuple/shape error.

Fix:
  1. Detect MediaPipe version and use the correct API
  2. If MediaPipe model unavailable, fall back to OpenCV Haar cascades
     (built into OpenCV, zero downloads needed)
  3. All image I/O is fully defensive (PIL/numpy/path/any mode)
"""

import sys, os, gc, logging, time, urllib.request
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional, Union
import traceback

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# SAFE IMAGE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def to_pil_rgb(img) -> Image.Image:
    if img is None:
        raise ValueError("Image is None")
    if isinstance(img, str):
        return Image.open(img).convert("RGB")
    if isinstance(img, np.ndarray):
        img = img.astype(np.uint8)
        if img.ndim == 2:
            return Image.fromarray(img, "L").convert("RGB")
        if img.ndim == 3 and img.shape[2] == 4:
            return Image.fromarray(img, "RGBA").convert("RGB")
        return Image.fromarray(img, "RGB")
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    raise TypeError(f"Cannot convert {type(img)} to PIL RGB")

def to_pil_rgba(img) -> Image.Image:
    if img is None:
        raise ValueError("Image is None")
    if isinstance(img, str):
        return Image.open(img).convert("RGBA")
    if isinstance(img, np.ndarray):
        img = img.astype(np.uint8)
        if img.ndim == 2:
            return Image.fromarray(img, "L").convert("RGBA")
        if img.ndim == 3 and img.shape[2] == 4:
            return Image.fromarray(img, "RGBA")
        return Image.fromarray(img, "RGB").convert("RGBA")
    if isinstance(img, Image.Image):
        return img.convert("RGBA")
    raise TypeError(f"Cannot convert {type(img)} to PIL RGBA")

def safe_alpha(img: Image.Image) -> np.ndarray:
    """Always returns uint8 (H,W) alpha array regardless of input mode."""
    return np.array(img.convert("RGBA"))[:, :, 3]

# ─────────────────────────────────────────────────────────────────────────────
# FACE DETECTION  — tries 3 methods in order
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Alignment:
    eye_center:  Tuple[float, float]
    eye_dist:    float
    rotation:    float
    left_pupil:  Tuple[float, float]
    right_pupil: Tuple[float, float]
    nasion:      Tuple[float, float]
    eye_y:       float
    img_w:       int
    img_h:       int


# ── Method A: MediaPipe new Tasks API (0.10+) ────────────────────────────────
MP_MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"
MP_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

def _download_mp_model():
    MP_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MP_MODEL_PATH.exists():
        return True
    log.info(f"Downloading MediaPipe model → {MP_MODEL_PATH}")
    try:
        urllib.request.urlretrieve(MP_MODEL_URL, MP_MODEL_PATH)
        log.info(f"Downloaded ({MP_MODEL_PATH.stat().st_size // 1024} KB)")
        return True
    except Exception as e:
        log.warning(f"Model download failed: {e}")
        return False

def _detect_mediapipe_new(img_rgb: np.ndarray, W: int, H: int) -> Optional[Alignment]:
    """MediaPipe Tasks API (mediapipe >= 0.10)"""
    try:
        import mediapipe as mp
        if not _download_mp_model():
            return None
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MP_MODEL_PATH)),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        with FaceLandmarker.create_from_options(options) as landmarker:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=img_rgb.astype(np.uint8)
            )
            result = landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        # Landmark indices same as old API
        LEFT_PUPIL  = 468
        RIGHT_PUPIL = 473
        NASION      = 168

        def lm(i):
            l = lms[i]
            return l.x * W, l.y * H

        # Use pupil landmarks if available (478 landmarks), else eye corners
        if len(lms) > RIGHT_PUPIL:
            lx, ly = lm(LEFT_PUPIL)
            rx, ry = lm(RIGHT_PUPIL)
        else:
            LEFT_EYE  = [33,7,163,144,145,153,154,155,133]
            RIGHT_EYE = [362,382,381,380,374,373,390,249,263]
            lx = np.mean([lms[i].x for i in LEFT_EYE])  * W
            ly = np.mean([lms[i].y for i in LEFT_EYE])  * H
            rx = np.mean([lms[i].x for i in RIGHT_EYE]) * W
            ry = np.mean([lms[i].y for i in RIGHT_EYE]) * H

        nx, ny = lm(NASION)
        return _make_alignment(lx, ly, rx, ry, nx, ny, W, H)

    except Exception as e:
        log.warning(f"MediaPipe new API failed: {e}")
        return None


# ── Method B: MediaPipe legacy (< 0.10, has mp.solutions) ────────────────────
def _detect_mediapipe_legacy(img_rgb: np.ndarray, W: int, H: int) -> Optional[Alignment]:
    try:
        import mediapipe as mp
        solutions = getattr(mp, "solutions", None)
        if solutions is None:
            return None
        with solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.5
        ) as mesh:
            res = mesh.process(img_rgb)

        if not res.multi_face_landmarks:
            return None

        lms = res.multi_face_landmarks[0].landmark
        L_PUPIL, R_PUPIL, NASION = 468, 473, 168
        LEFT_EYE  = [33,7,163,144,145,153,154,155,133]
        RIGHT_EYE = [362,382,381,380,374,373,390,249,263]

        if len(lms) > R_PUPIL:
            lx, ly = lms[L_PUPIL].x * W, lms[L_PUPIL].y * H
            rx, ry = lms[R_PUPIL].x * W, lms[R_PUPIL].y * H
        else:
            lx = np.mean([lms[i].x for i in LEFT_EYE]) * W
            ly = np.mean([lms[i].y for i in LEFT_EYE]) * H
            rx = np.mean([lms[i].x for i in RIGHT_EYE]) * W
            ry = np.mean([lms[i].y for i in RIGHT_EYE]) * H

        nx, ny = lms[NASION].x * W, lms[NASION].y * H
        return _make_alignment(lx, ly, rx, ry, nx, ny, W, H)

    except Exception as e:
        log.warning(f"MediaPipe legacy API failed: {e}")
        return None


# ── Method C: OpenCV Haar cascades (always works, no downloads) ───────────────
def _detect_opencv(img_rgb: np.ndarray, W: int, H: int) -> Optional[Alignment]:
    try:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        face_cc = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        eye_cc  = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml")

        faces = face_cc.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(80, 80), flags=cv2.CASCADE_SCALE_IMAGE)

        if len(faces) == 0:
            # Try more aggressive detection
            faces = face_cc.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=3, minSize=(60, 60))
        if len(faces) == 0:
            log.warning("OpenCV: no face found")
            return None

        # Largest face
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        face_roi = gray[fy:fy+fh, fx:fx+fw]

        eyes = eye_cc.detectMultiScale(
            face_roi, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))

        if len(eyes) >= 2:
            # Sort by x position (left eye first)
            eyes = sorted(eyes, key=lambda e: e[0])[:2]
            (ex1, ey1, ew1, eh1) = eyes[0]
            (ex2, ey2, ew2, eh2) = eyes[1]
            lx = float(fx + ex1 + ew1 // 2)
            ly = float(fy + ey1 + eh1 // 2)
            rx = float(fx + ex2 + ew2 // 2)
            ry = float(fy + ey2 + eh2 // 2)
        else:
            log.warning("OpenCV: eyes not found, estimating from face box")
            # Estimate eye positions from face geometry
            lx = float(fx + fw * 0.30)
            rx = float(fx + fw * 0.70)
            ly = ry = float(fy + fh * 0.38)

        # Nasion = between eyes, slightly below eye level
        nx = float((lx + rx) / 2)
        ny = float((ly + ry) / 2 + abs(rx - lx) * 0.05)

        return _make_alignment(lx, ly, rx, ry, nx, ny, W, H)

    except Exception as e:
        log.warning(f"OpenCV detection failed: {e}")
        return None


def _make_alignment(lx, ly, rx, ry, nx, ny, W, H) -> Alignment:
    eye_dist = float(np.hypot(rx - lx, ry - ly))
    rotation = float(np.degrees(np.arctan2(ry - ly, rx - lx)))
    eye_y    = float((ly + ry) / 2)
    eye_cx   = float((lx + rx) / 2)
    eye_cy   = float((ly + ry) / 2)
    log.info(f"Face: eye_dist={eye_dist:.0f}px  rot={rotation:.1f}°  "
             f"eye_y={eye_y:.0f}  nasion=({nx:.0f},{ny:.0f})")
    return Alignment(
        eye_center=(eye_cx, eye_cy), eye_dist=eye_dist, rotation=rotation,
        left_pupil=(lx, ly), right_pupil=(rx, ry),
        nasion=(nx, ny), eye_y=eye_y, img_w=W, img_h=H,
    )


def detect_face(image: Image.Image) -> Optional[Alignment]:
    """Try MediaPipe new → MediaPipe legacy → OpenCV. Returns None only if all fail."""
    img_rgb = np.array(image.convert("RGB"))
    H, W    = img_rgb.shape[:2]

    for method in [_detect_mediapipe_new,
                   _detect_mediapipe_legacy,
                   _detect_opencv]:
        result = method(img_rgb, W, H)
        if result is not None:
            return result

    log.error("All face detection methods failed")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# MASK GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def make_mask(al: Alignment, dilation: float = 1.4, blur: int = 18) -> Image.Image:
    mask  = Image.new("L", (al.img_w, al.img_h), 0)
    cx    = al.eye_center[0]
    cy    = al.eye_y
    d     = al.eye_dist
    ew    = int(d * dilation * 2)
    eh    = int(d * 0.52 * dilation * 2)
    tmp   = Image.new("L", (ew * 2, eh * 2), 0)
    ImageDraw.Draw(tmp).ellipse([ew//2, eh//2, ew+ew//2, eh+eh//2], fill=255)
    tmp   = tmp.rotate(-al.rotation, expand=False)
    mask.paste(tmp, (int(cx - ew), int(cy - eh)), tmp)
    return mask.filter(ImageFilter.GaussianBlur(blur))


# ─────────────────────────────────────────────────────────────────────────────
# EYEWEAR ALIGNMENT
# ─────────────────────────────────────────────────────────────────────────────

def detect_eyewear_geometry(eyewear: Image.Image) -> Tuple[float, float, float]:
    alpha = safe_alpha(eyewear)
    _, binary = cv2.threshold(alpha, 20, 255, cv2.THRESH_BINARY)
    rows    = np.any(binary > 0, axis=1)
    cols    = np.any(binary > 0, axis=0)
    row_idx = np.where(rows)[0]
    col_idx = np.where(cols)[0]
    ew_w, ew_h = eyewear.size

    if len(row_idx) == 0 or len(col_idx) == 0:
        return float(ew_w * 0.75), ew_w / 2.0, ew_h * 0.40

    top, bottom = int(row_idx[0]), int(row_idx[-1])
    left, right = int(col_idx[0]), int(col_idx[-1])
    span_px = float(max(right - left, 1))
    lens_cx = float((left + right) / 2.0)
    mid_row = (top + bottom) / 2.0
    top_half = binary[top:int(mid_row), left:right + 1]
    if top_half.any():
        ys, _ = np.where(top_half > 0)
        lens_cy = top + float(np.mean(ys))
    else:
        lens_cy = float((top + bottom) / 2.0)
    return span_px, lens_cx, lens_cy


def add_shadow(img: Image.Image, strength: float = 0.28) -> Image.Image:
    a_arr   = safe_alpha(img)
    a_img   = Image.fromarray(a_arr).filter(ImageFilter.GaussianBlur(5))
    base    = Image.new("RGBA", img.size, (0, 0, 0, 0))
    layer   = Image.new("RGBA", img.size, (10, 10, 10, int(255 * strength)))
    base.paste(layer, mask=a_img)
    shifted = Image.new("RGBA", img.size, (0, 0, 0, 0))
    shifted.paste(base, (2, 3))
    return Image.alpha_composite(shifted, img)


def align_eyewear(face, eyewear_raw, al: Alignment,
                  scale_factor: float = 1.0,
                  v_offset: float = 0.0) -> Tuple[Image.Image, Image.Image]:
    face_rgba = to_pil_rgb(face).convert("RGBA")
    eyewear   = to_pil_rgba(eyewear_raw)
    W, H      = face_rgba.size
    ew_w, ew_h = eyewear.size

    span_px, lens_cx, lens_cy = detect_eyewear_geometry(eyewear)
    if span_px < 10:
        span_px = ew_w * 0.75

    scale  = (al.eye_dist * scale_factor) / span_px
    new_w  = max(int(ew_w * scale), 1)
    new_h  = max(int(ew_h * scale), 1)
    ew_s   = eyewear.resize((new_w, new_h), Image.LANCZOS)
    lcx_s  = lens_cx * scale
    lcy_s  = lens_cy * scale

    angle  = -al.rotation
    ew_r   = ew_s.rotate(angle, resample=Image.BICUBIC,
                          expand=True, fillcolor=(0, 0, 0, 0))
    rw, rh = ew_r.size
    rad    = np.radians(-angle)
    cx0, cy0 = new_w / 2.0, new_h / 2.0
    lx_r = cx0 + (lcx_s-cx0)*np.cos(rad) - (lcy_s-cy0)*np.sin(rad) + (rw-new_w)/2
    ly_r = cy0 + (lcx_s-cx0)*np.sin(rad) + (lcy_s-cy0)*np.cos(rad) + (rh-new_h)/2

    ew_final = add_shadow(ew_r)
    tx = al.nasion[0]
    ty = al.eye_y + v_offset * al.eye_dist
    px = int(tx - lx_r)
    py = int(ty - ly_r)
    log.info(f"Paste: scale={scale:.3f}  ({px},{py})")

    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.paste(ew_final, (px, py), ew_final)
    arr = np.array(canvas, dtype=np.float32)
    arr[:, :, 3] = cv2.GaussianBlur(arr[:, :, 3], (7, 7), 0)
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return Image.alpha_composite(face_rgba, canvas), canvas


def compute_frame_type(eyewear) -> str:
    img   = to_pil_rgba(eyewear)
    alpha = safe_alpha(img)
    rows  = np.any(alpha > 20, axis=1)
    cols  = np.any(alpha > 20, axis=0)
    ratio = max(int(np.sum(cols)), 1) / max(int(np.sum(rows)), 1)
    if ratio > 4.5:   return "slim rectangular"
    elif ratio > 3.0: return "rectangular"
    elif ratio > 2.0: return "round"
    else:             return "oversized square"


# ─────────────────────────────────────────────────────────────────────────────
# DIFFUSION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

PROMPT = (
    "RAW photo, a real person wearing {frame_type} eyeglasses, "
    "frames sitting naturally on nose bridge, nose pads touching skin, "
    "temples extending to ears, correct perspective and depth, "
    "soft shadows under nose pads, photorealistic, sharp focus, "
    "natural lighting, 85mm portrait, f/2.8"
)
NEGATIVE = (
    "floating glasses, pasted glasses, sticker, overlay, bad proportions, "
    "cartoon, illustration, anime, blurry, watermark, deformed, low quality"
)
SD_MODEL = "runwayml/stable-diffusion-inpainting"
CN_CANNY = "lllyasviel/sd-controlnet-canny"

_pipe = None
_pipe_mode = None

def _optimise(pipe):
    pipe.enable_sequential_cpu_offload()
    pipe.enable_attention_slicing(1)
    try:
        pipe.enable_xformers_memory_efficient_attention()
        log.info("xformers enabled")
    except Exception:
        pass
    return pipe

def get_pipe():
    global _pipe, _pipe_mode
    if _pipe is not None:
        return _pipe, _pipe_mode
    try:
        import torch
        from diffusers import (
            StableDiffusionInpaintPipeline,
            ControlNetModel,
            StableDiffusionControlNetInpaintPipeline,
            EulerDiscreteScheduler,
        )
    except ImportError as e:
        log.error(f"Missing package: {e}")
        return None, None

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device == "cuda" else torch.float32
    log.info(f"Building pipeline: {device} {dtype}")

    for builder, mode in [
        (_build_ip_adapter, "ip_adapter"),
        (_build_controlnet, "controlnet"),
        (_build_plain,      "plain"),
    ]:
        try:
            pipe = builder(dtype)
            _optimise(pipe)
            _pipe, _pipe_mode = pipe, mode
            log.info(f"Pipeline ready: {mode}")
            return _pipe, _pipe_mode
        except Exception as e:
            log.warning(f"{mode} failed: {e}")

    log.error("All pipeline builds failed")
    return None, None

def _build_ip_adapter(dtype):
    import torch
    from diffusers import StableDiffusionInpaintPipeline, EulerDiscreteScheduler
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        SD_MODEL, torch_dtype=dtype, safety_checker=None)
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing")
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models",
                         weight_name="ip-adapter_sd15.bin")
    pipe.set_ip_adapter_scale(0.6)
    return pipe

def _build_controlnet(dtype):
    import torch
    from diffusers import (ControlNetModel,
                           StableDiffusionControlNetInpaintPipeline,
                           EulerDiscreteScheduler)
    cn = ControlNetModel.from_pretrained(CN_CANNY, torch_dtype=dtype)
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        SD_MODEL, controlnet=cn, torch_dtype=dtype, safety_checker=None)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe

def _build_plain(dtype):
    import torch
    from diffusers import StableDiffusionInpaintPipeline, EulerDiscreteScheduler
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        SD_MODEL, torch_dtype=dtype, safety_checker=None)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe

def eyewear_canny(eyewear: Image.Image) -> Image.Image:
    bg = Image.new("RGB", eyewear.size, (255, 255, 255))
    bg.paste(eyewear, mask=Image.fromarray(safe_alpha(eyewear)))
    gray  = np.array(bg.convert("L").resize((512, 512), Image.LANCZOS))
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    return Image.fromarray(edges).convert("RGB")

def blend_result(orig: Image.Image, inpainted: Image.Image,
                 mask: Image.Image, feather: int = 20) -> Image.Image:
    o = np.array(orig.convert("RGB").resize((512,512),Image.LANCZOS), dtype=np.float32)
    i = np.array(inpainted.convert("RGB").resize((512,512),Image.LANCZOS), dtype=np.float32)
    m = np.array(mask.resize((512,512),Image.LANCZOS).convert("L"), dtype=np.float32)
    m = cv2.GaussianBlur(m, (feather*2+1, feather*2+1), 0)
    m = np.clip(m * 1.4, 0, 255) / 255.0
    blended = o*(1-m[:,:,None]) + i*(m[:,:,None])
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))

def run_diffusion(face: Image.Image, mask: Image.Image, eyewear: Image.Image,
                  frame_type: str = "rectangular", steps: int = 30,
                  strength: float = 0.98, guidance: float = 7.5,
                  seed: int = 42) -> Image.Image:
    import torch
    pipe, mode = get_pipe()
    if pipe is None:
        log.warning("No diffusion pipeline — returning geometric overlay")
        return face.convert("RGB").resize((512, 512), Image.LANCZOS)

    face_512 = face.convert("RGB").resize((512, 512), Image.LANCZOS)
    m_arr = np.array(mask.resize((512,512),Image.LANCZOS).convert("L"))
    m_arr = np.clip(m_arr.astype(np.float32)*1.5, 0, 255).astype(np.uint8)
    m_arr = cv2.dilate(m_arr, np.ones((10,10),np.uint8), iterations=1)
    mask_512 = Image.fromarray(m_arr)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev).manual_seed(seed)
    prompt = PROMPT.format(frame_type=frame_type)

    kwargs = dict(
        prompt=prompt, negative_prompt=NEGATIVE,
        image=face_512, mask_image=mask_512,
        num_inference_steps=steps, guidance_scale=guidance,
        generator=gen, height=512, width=512, strength=strength,
    )
    if mode == "ip_adapter":
        kwargs["ip_adapter_image"] = eyewear.convert("RGB").resize((224,224))
    elif mode == "controlnet":
        kwargs["control_image"] = eyewear_canny(eyewear).resize((512,512))
        kwargs["controlnet_conditioning_scale"] = 0.7
    elif mode == "plain":
        kwargs["prompt"] = (f"RAW portrait, real person wearing {frame_type} "
                            "eyeglasses on nose, photorealistic, 85mm, sharp")
        kwargs["guidance_scale"] = 9.0

    log.info(f"Inpainting: mode={mode}  steps={steps}  strength={strength}")
    with torch.inference_mode():
        result = pipe(**kwargs)

    final = blend_result(face, result.images[0], mask, feather=18)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return final


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def tryon(face_input, eyewear_input,
          use_diffusion: bool  = True,
          scale:         float = 1.0,
          v_offset:      float = 0.0,
          steps:         int   = 30,
          strength:      float = 0.98,
          seed:          int   = 42) -> Tuple[Image.Image, Image.Image]:
    face    = to_pil_rgb(face_input)
    eyewear = to_pil_rgba(eyewear_input)

    al = detect_face(face)
    if al is None:
        raise RuntimeError("No face detected. Use a clear frontal photo.")

    frame_type = compute_frame_type(eyewear)
    log.info(f"Frame type: {frame_type}")

    composited, _ = align_eyewear(face, eyewear, al,
                                   scale_factor=scale, v_offset=v_offset)
    geometric = composited.convert("RGB").resize((512, 512), Image.LANCZOS)
    mask      = make_mask(al)

    if use_diffusion:
        result = run_diffusion(face, mask, eyewear, frame_type=frame_type,
                               steps=steps, strength=strength, seed=seed)
    else:
        result = geometric

    return geometric, result


# ─────────────────────────────────────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────────────────────────────────────

def build_ui():
    import gradio as gr

    ASSETS = Path(__file__).parent / "assets" / "eyewear"
    CAT    = {p.stem.replace("_"," ").title(): str(p)
              for p in sorted(ASSETS.glob("*.png"))} if ASSETS.exists() else {}

    def run(face_img, ew_upload, cat_choice,
            use_diff, steps, seed, strength, scale, v_off,
            progress=gr.Progress(track_tqdm=True)):
        try:
            if face_img is None:
                return None, None, "⚠️ Upload a face photo first."
            if ew_upload is not None:
                ew_src = ew_upload
            elif cat_choice and cat_choice in CAT:
                ew_src = CAT[cat_choice]
            else:
                return None, None, "⚠️ Upload eyewear PNG or pick from catalogue."

            progress(0.10, desc="Detecting face …")
            t0 = time.time()
            geo, result = tryon(
                face_input=face_img, eyewear_input=ew_src,
                use_diffusion=bool(use_diff),
                scale=float(scale), v_offset=float(v_off),
                steps=int(steps), strength=float(strength), seed=int(seed),
            )
            elapsed = time.time() - t0
            mode    = "Diffusion" if use_diff else "Geometric preview"
            status  = f"✅ {elapsed:.1f}s | {mode} | scale={scale:.2f} | v={v_off:+.2f}"
            return np.array(geo), np.array(result), status

        except Exception as e:
            traceback.print_exc()
            return None, None, f"❌ Error: {e}"

    CSS = """
    :root{--c:#6c63ff;--g:#f4c542;--bg:#0d0d14;--mid:#1a1a2e;--t:#e8e8f0}
    body,.gradio-container{background:var(--bg)!important;color:var(--t)!important}
    .hdr{text-align:center;padding:1.4rem 1rem .4rem}
    .hdr h1{font-size:2rem;font-weight:800;
      background:linear-gradient(135deg,var(--c),var(--g));
      -webkit-background-clip:text;-webkit-text-fill-color:transparent}
    .hdr p{color:#8888aa;font-size:.85rem}
    .card{background:var(--mid)!important;border:1px solid #2a2a45!important;
      border-radius:12px!important;padding:.9rem!important}
    .go{background:linear-gradient(135deg,var(--c),#9b59b6)!important;
      border:none!important;border-radius:10px!important;
      font-weight:700!important;font-size:1rem!important}
    .tip{background:#111128;border:1px solid #2a2a55;border-radius:10px;
      padding:.8rem 1rem;font-size:.82rem;color:#aaaacc;line-height:1.8}
    .tip b{color:var(--g)}
    """

    TIP = """<div class="tip">
    <b>🎯 Workflow:</b><br>
    1. Upload face photo + eyewear PNG (transparent background)<br>
    2. Run with <b>Diffusion OFF</b> — check Geometric Preview alignment<br>
    3. Tune <b>Scale</b> and <b>V-offset</b> until preview looks right<br>
    4. Turn <b>Diffusion ON</b> — glasses get drawn onto your face (not pasted)<br>
    <b>Strength 0.95–0.99</b> = redraws eye region from scratch (real try-on)
    </div>"""

    with gr.Blocks(css=CSS, title="Eyewear Try-On") as demo:
        gr.HTML('<div class="hdr"><h1>🕶️ Virtual Eyewear Try-On</h1>'
                '<p>SD Inpainting · IP-Adapter · OpenCV fallback · 4 GB VRAM</p></div>')
        gr.HTML(TIP)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, elem_classes="card"):
                gr.Markdown("### 📥 Inputs")
                face_in = gr.Image(label="Face Photo",
                                   sources=["upload","webcam"],
                                   type="numpy", height=240)
                with gr.Tabs():
                    with gr.Tab("Upload PNG"):
                        ew_up = gr.Image(label="Eyewear PNG (transparent bg)",
                                         type="numpy", height=140)
                    with gr.Tab("Catalogue"):
                        cat_dd = gr.Dropdown(
                            choices=list(CAT.keys()) or ["(add PNGs to assets/eyewear/)"],
                            label="Choose glasses", value=None)

                gr.Markdown("---\n### 🎯 Alignment")
                with gr.Row():
                    scale_s = gr.Slider(.6, 1.4, step=.05, value=1.0, label="Scale")
                    voff_s  = gr.Slider(-.5, .5, step=.05, value=0.0, label="V-offset (↑neg/↓pos)")

                gr.Markdown("### ⚙️ Diffusion")
                use_diff = gr.Checkbox(label="Use Diffusion (draws glasses on face, ~30–60s)",
                                       value=True)
                with gr.Row():
                    steps_s = gr.Slider(15, 50, step=1,   value=30, label="Steps")
                    seed_s  = gr.Slider(0, 9999, step=1,  value=42, label="Seed")
                str_s = gr.Slider(.70, 1.0, step=.01, value=0.98,
                                  label="Strength (0.95–0.99 = redraw from scratch)")
                go_btn = gr.Button("✨ Generate Try-On", variant="primary",
                                   elem_classes="go")

            with gr.Column(scale=1, elem_classes="card"):
                gr.Markdown("### 📤 Results")
                result_img  = gr.Image(label="✅ Diffusion result",
                                       type="numpy", height=290, interactive=False)
                preview_img = gr.Image(label="👁 Geometric preview (tune alignment here)",
                                       type="numpy", height=220, interactive=False)
                status_box  = gr.Textbox(label="Status", interactive=False,
                                         value="Ready. Upload face + eyewear → Generate.")

        go_btn.click(
            fn=run,
            inputs=[face_in, ew_up, cat_dd, use_diff,
                    steps_s, seed_s, str_s, scale_s, voff_s],
            outputs=[preview_img, result_img, status_box],
            show_progress=True,
        )
    return demo


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--share",        action="store_true")
    p.add_argument("--port",         type=int,   default=7860)
    p.add_argument("--no-diffusion", action="store_true")
    p.add_argument("--face",         default=None)
    p.add_argument("--eyewear",      default=None)
    p.add_argument("--output",       default="output.png")
    p.add_argument("--scale",        type=float, default=1.0)
    p.add_argument("--v-offset",     type=float, default=0.0)
    p.add_argument("--steps",        type=int,   default=30)
    p.add_argument("--strength",     type=float, default=0.98)
    p.add_argument("--seed",         type=int,   default=42)
    args = p.parse_args()

    if args.face and args.eyewear:
        geo, result = tryon(
            args.face, args.eyewear,
            use_diffusion=not args.no_diffusion,
            scale=args.scale, v_offset=args.v_offset,
            steps=args.steps, strength=args.strength, seed=args.seed,
        )
        result.save(args.output)
        geo.save(args.output.replace(".png","_preview.png"))
        print(f"✓ Saved: {args.output}")
    else:
        demo = build_ui()
        demo.launch(server_name="0.0.0.0", server_port=args.port,
                    share=args.share, show_error=True)