"""
Gradio UI — Virtual Eyewear Try-On v3
Real diffusion try-on (not overlay)
"""

import argparse, logging, sys, time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))
from tryon_system import EyewearTryOnSystem

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")

parser = argparse.ArgumentParser()
parser.add_argument("--share",         action="store_true")
parser.add_argument("--no-diffusion",  action="store_true")
parser.add_argument("--steps",         type=int,   default=30)
parser.add_argument("--seed",          type=int,   default=42)
parser.add_argument("--port",          type=int,   default=7860)
CLI = parser.parse_args()

SYSTEM = EyewearTryOnSystem(
    use_diffusion    = not CLI.no_diffusion,
    num_steps        = CLI.steps,
    seed             = CLI.seed,
    inpaint_strength = 0.98,
)

ASSETS_DIR      = Path(__file__).parent / "assets" / "eyewear"
CATALOGUE_NAMES = {p.stem.replace("_"," ").title(): str(p)
                   for p in sorted(ASSETS_DIR.glob("*.png"))} if ASSETS_DIR.exists() else {}


def run_tryon(face_image, eyewear_upload, catalogue_choice,
              use_diffusion, steps, seed, strength,
              scale_factor, v_offset,
              progress=gr.Progress(track_tqdm=True)):

    if face_image is None:
        return None, None, "⚠️ Please upload a face image."

    if eyewear_upload is not None:
        eyewear_src   = Image.fromarray(eyewear_upload).convert("RGBA")
        eyewear_label = "uploaded eyewear"
    elif catalogue_choice and catalogue_choice in CATALOGUE_NAMES:
        eyewear_src   = CATALOGUE_NAMES[catalogue_choice]
        eyewear_label = catalogue_choice
    else:
        return None, None, "⚠️ Please upload eyewear or choose from catalogue."

    face_pil = Image.fromarray(face_image).convert("RGB")

    if SYSTEM.diffusion:
        SYSTEM.diffusion.num_steps        = int(steps)
        SYSTEM.diffusion.seed             = int(seed)
        SYSTEM.diffusion.inpaint_strength = float(strength)

    t0 = time.time()

    try:
        progress(0.15, desc="Detecting landmarks …")
        geometric = SYSTEM.get_geometric_preview(
            face_pil, eyewear_src,
            scale_factor=float(scale_factor), v_offset=float(v_offset),
        )

        if use_diffusion:
            progress(0.40, desc="Running diffusion — drawing glasses onto face …")
            result = SYSTEM.run(
                face_pil, eyewear_src,
                use_diffusion=True,
                scale_factor=float(scale_factor), v_offset=float(v_offset),
            )
            mode_label = f"Diffusion (strength={strength:.2f})"
        else:
            result = geometric
            mode_label = "Geometric preview"

        elapsed = time.time() - t0
        status = (f"✅ {elapsed:.1f}s | {mode_label} | "
                  f"Scale {scale_factor:.2f} | V-offset {v_offset:+.2f}")
        return np.array(geometric), np.array(result), status

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, None, f"❌ Error: {str(e)}"


CSS = """
:root{--brand:#6c63ff;--gold:#f4c542;--bg:#0d0d14;--mid:#1a1a2e;--txt:#e8e8f0}
body,.gradio-container{background:var(--bg)!important;color:var(--txt)!important}
.hdr{text-align:center;padding:1.6rem 1rem .4rem}
.hdr h1{font-size:2.1rem;font-weight:800;letter-spacing:-.03em;
  background:linear-gradient(135deg,var(--brand),var(--gold));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hdr p{color:#8888aa;font-size:.88rem}
.card{background:var(--mid)!important;border:1px solid #2a2a45!important;
  border-radius:14px!important;padding:1rem!important}
button.go{background:linear-gradient(135deg,var(--brand),#9b59b6)!important;
  border:none!important;border-radius:10px!important;font-weight:700!important;
  font-size:1rem!important;padding:.7rem 1.8rem!important}
.explain{background:#111128;border:1px solid #2a2a55;border-radius:10px;
  padding:.9rem 1.1rem;font-size:.83rem;color:#aaaacc;line-height:1.8}
.explain b{color:#f4c542} .explain code{color:#6c63ff;font-size:.8rem}
"""

EXPLAIN = """
<div class="explain">
<b>🧠 How this works (v3 — real try-on, not overlay)</b><br>
<b>Geometric preview</b> = fast landmark overlay so you can check placement<br>
<b>Diffusion result</b> = SD1.5 inpainting draws the glasses <i>onto your face</i> from scratch:<br>
&nbsp;&nbsp;• Init image = your <b>original clean face</b> (not the sticker)<br>
&nbsp;&nbsp;• Mask = eye region only<br>
&nbsp;&nbsp;• IP-Adapter = eyewear PNG injected into cross-attention (model sees what glasses look like)<br>
&nbsp;&nbsp;• Strength 0.95–0.99 = model <b>regenerates</b> the eye region, not just refines<br>
&nbsp;&nbsp;• Result blended back → your skin/hair stays identical, only glasses region changes<br>
<b>Tip:</b> use the geometric preview to nail alignment first, then run diffusion once.
</div>
"""

with gr.Blocks(css=CSS, title="Virtual Eyewear Try-On v3") as demo:
    gr.HTML('<div class="hdr"><h1>🕶️ Virtual Eyewear Try-On</h1>'
            '<p>IP-Adapter · SD1.5 Inpainting · ControlNet-Canny · 4 GB VRAM</p></div>')
    gr.HTML(EXPLAIN)

    with gr.Row(equal_height=False):
        # ── LEFT: inputs ──────────────────────────────────────────────
        with gr.Column(scale=1, elem_classes="card"):
            gr.Markdown("### 📥 Inputs")
            face_input = gr.Image(label="Face Image",
                                  sources=["upload","webcam"],
                                  type="numpy", height=250)

            gr.Markdown("#### 🕶️ Eyewear (use transparent-background PNG)")
            with gr.Tabs():
                with gr.Tab("Upload PNG"):
                    eyewear_upload = gr.Image(
                        label="Eyewear PNG", type="numpy", height=150)
                with gr.Tab("Catalogue"):
                    catalogue_dd = gr.Dropdown(
                        choices=list(CATALOGUE_NAMES.keys()) or ["(add PNGs to assets/eyewear/)"],
                        label="Catalogue", value=None)

            gr.Markdown("---\n### 🎯 Alignment (use Geometric Preview to tune)")
            with gr.Row():
                scale_s    = gr.Slider(.6, 1.4, step=.05, value=1.0,  label="Scale")
                v_offset_s = gr.Slider(-.5, .5, step=.05, value=0.0,  label="V-offset (up←→down)")

            gr.Markdown("### ⚙️ Diffusion")
            use_diff = gr.Checkbox(label="Use Diffusion (draws glasses on face)",
                                   value=not CLI.no_diffusion)
            with gr.Row():
                steps_s    = gr.Slider(15, 50, step=1,    value=CLI.steps, label="Steps")
                seed_s     = gr.Slider(0, 9999, step=1,   value=CLI.seed,  label="Seed")
            strength_s = gr.Slider(.70, 1.00, step=.01, value=0.98,
                label="Inpaint strength  (0.95–0.99 = draw from scratch, 0.7 = refine overlay)")

            run_btn = gr.Button("✨ Generate", variant="primary", elem_classes="go")

        # ── RIGHT: outputs ────────────────────────────────────────────
        with gr.Column(scale=1, elem_classes="card"):
            gr.Markdown("### 📤 Results")
            result_img = gr.Image(
                label="Diffusion result — glasses grown onto face",
                type="numpy", height=300, interactive=False)
            preview_img = gr.Image(
                label="Geometric preview — tune alignment here first",
                type="numpy", height=230, interactive=False)
            status_box = gr.Textbox(
                label="Status", interactive=False,
                value="Upload face + eyewear, tune preview, then run diffusion.")

    run_btn.click(
        fn=run_tryon,
        inputs=[face_input, eyewear_upload, catalogue_dd,
                use_diff, steps_s, seed_s, strength_s,
                scale_s, v_offset_s],
        outputs=[preview_img, result_img, status_box],
        show_progress=True,
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=CLI.port,
                share=CLI.share, show_error=True)
