# ============================================================
# setup.ps1 — One-shot setup for Virtual Eyewear Try-On (Windows)
# ============================================================

$ErrorActionPreference = "Stop"

Write-Host "------------------------------------------"
Write-Host "  Virtual Eyewear Try-On - Windows Setup"
Write-Host "------------------------------------------"

# ── 1. Create Directories ──────────────────────────────────
Write-Host "[1/6] Creating directory structure ..."
$dirs = @("assets/eyewear", "assets/faces", "outputs", "src")
foreach ($dir in $dirs) {
    if (!(Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
        Write-Host "    Created $dir"
    }
}

# ── 2. Virtual Environment ──────────────────────────────────
if (!(Test-Path "venv")) {
    Write-Host "[2/6] Creating virtual environment ..."
    python -m venv venv
}
$python = ".\venv\Scripts\python.exe"
$pip = ".\venv\Scripts\pip.exe"

Write-Host "    Upgrading pip ..."
& $pip install --upgrade pip --quiet

# ── 3. Install Dependencies ────────────────────────────────
Write-Host "[3/6] Installing dependencies ..."

# Detect CUDA
$cuda_available = $false
try {
    & nvidia-smi | Out-Null
    $cuda_available = $true
    Write-Host "    NVIDIA GPU detected. Installing CUDA PyTorch ..."
} catch {
    Write-Host "    No NVIDIA GPU detected. Installing CPU PyTorch ..."
}

if ($cuda_available) {
    & $pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 --index-url https://download.pytorch.org/whl/cu118 --quiet
    & $pip install xformers==0.0.25.post1 --index-url https://download.pytorch.org/whl/cu118 --quiet
} else {
    & $pip install torch==2.2.2 torchvision==0.17.2 --quiet
}

& $pip install -r requirements.txt --quiet

# ── 4. Download Sample Dataset ─────────────────────────────
Write-Host "[4/6] Downloading sample dataset ..."
if (Test-Path "download_dataset.ps1") {
    powershell -ExecutionPolicy Bypass -File .\download_dataset.ps1
}

# ── 5. Organize Code ──────────────────────────────────────
$files_to_move = @("face_processor.py", "eyewear_aligner.py", "diffusion_pipeline.py", "tryon_system.py")
foreach ($f in $files_to_move) {
    if (Test-Path $f) {
        Move-Item $f "src/$f" -Force
        Write-Host "    Moved $f to src/"
    }
}

# ── 6. Verify ──────────────────────────────────────────────
Write-Host "[6/6] Verifying installation ..."
& $python -c "import torch, mediapipe, diffusers, gradio; print('    PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"

Write-Host ""
Write-Host "Setup complete!"
Write-Host "Run: .\venv\Scripts\activate; python app.py"
