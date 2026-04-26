#!/usr/bin/env bash
# ============================================================
# setup.sh — One-shot setup for Virtual Eyewear Try-On System
# Usage: bash setup.sh [cuda_version]
#   cuda_version: cu118 (default) | cu121
# ============================================================

set -e
CUDA_VER="${1:-cu118}"

echo "══════════════════════════════════════════"
echo "  Virtual Eyewear Try-On — Setup"
echo "  CUDA: ${CUDA_VER}"
echo "══════════════════════════════════════════"

# ── Virtual environment ─────────────────────────────────────
if [ ! -d "venv" ]; then
    echo "[1/6] Creating virtual environment …"
    python3 -m venv venv
fi
source venv/bin/activate
pip install --upgrade pip --quiet

# ── PyTorch ────────────────────────────────────────────────
echo "[2/6] Installing PyTorch (${CUDA_VER}) …"
pip install torch==2.2.2+${CUDA_VER} torchvision==0.17.2+${CUDA_VER} \
    --index-url https://download.pytorch.org/whl/${CUDA_VER} \
    --quiet

# ── Main dependencies ───────────────────────────────────────
echo "[3/6] Installing dependencies …"
pip install -r requirements.txt --quiet

# ── xformers (optional but recommended) ────────────────────
echo "[4/6] Installing xformers (optional) …"
pip install xformers==0.0.25.post1 \
    --index-url https://download.pytorch.org/whl/${CUDA_VER} \
    --quiet 2>/dev/null && echo "    xformers ✓" || echo "    xformers skipped (not critical)"

# ── Sample eyewear assets ───────────────────────────────────
echo "[5/6] Creating assets directory …"
mkdir -p assets/eyewear outputs

# Download a couple of CC0 sample glasses PNGs
SAMPLES=(
    "https://raw.githubusercontent.com/nicholasgasior/glasses-pngs/main/wayfarer.png"
)
for URL in "${SAMPLES[@]}"; do
    FNAME=$(basename "$URL")
    if [ ! -f "assets/eyewear/${FNAME}" ]; then
        curl -sL "$URL" -o "assets/eyewear/${FNAME}" 2>/dev/null \
            && echo "    Downloaded ${FNAME}" \
            || echo "    Could not fetch ${FNAME} (add your own PNGs to assets/eyewear/)"
    fi
done

# ── Verify install ──────────────────────────────────────────
echo "[6/6] Verifying installation …"
python - <<'EOF'
import torch, mediapipe, diffusers, gradio
print(f"    torch      : {torch.__version__}  (CUDA: {torch.cuda.is_available()})")
print(f"    mediapipe  : {mediapipe.__version__}")
print(f"    diffusers  : {diffusers.__version__}")
print(f"    gradio     : {gradio.__version__}")
if torch.cuda.is_available():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"    GPU VRAM   : {vram_gb:.1f} GB ({torch.cuda.get_device_name(0)})")
EOF

echo ""
echo "══════════════════════════════════════════"
echo "  Setup complete!  Run:"
echo ""
echo "    source venv/bin/activate"
echo "    python app.py"
echo ""
echo "  Or for geometric-only demo (no GPU):"
echo "    python app.py --no-diffusion"
echo "══════════════════════════════════════════"
