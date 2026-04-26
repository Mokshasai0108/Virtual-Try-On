# ============================================================
# download_dataset.ps1 — Fetches sample assets for Try-On
# ============================================================

$ErrorActionPreference = "Continue"

Write-Host "    Downloading sample eyewear ..." -ForegroundColor Cyan

# Define paths
$eyewear_dir = "assets/eyewear"
$faces_dir   = "assets/faces"

# Ensure directories exist
if (!(Test-Path $eyewear_dir)) { New-Item -ItemType Directory -Path $eyewear_dir | Out-Null }
if (!(Test-Path $faces_dir)) { New-Item -ItemType Directory -Path $faces_dir | Out-Null }

# ── 1. Copy generated assets ──────────────────────────────
$brain_dir = "C:\Users\kmoks\.gemini\antigravity\brain\40d2a694-c9f4-44e1-b414-a94d61afe58d"

$assets = @{
    "wayfarer_glasses_*.png"   = "$eyewear_dir/wayfarer.png"
    "aviator_glasses_*.png"    = "$eyewear_dir/aviator.png"
    "round_glasses_*.png"      = "$eyewear_dir/round.png"
    "cateye_glasses_*.png"     = "$eyewear_dir/cateye.png"
    "sport_sunglasses_*.png"   = "$eyewear_dir/sport.png"
    "clubmaster_glasses_*.png" = "$eyewear_dir/clubmaster.png"
    "oversized_sunglasses_*.png" = "$eyewear_dir/oversized.png"
    "business_glasses_*.png"   = "$eyewear_dir/business.png"
    "rimless_glasses_*.png"    = "$eyewear_dir/rimless.png"
    "steampunk_goggles_*.png"  = "$eyewear_dir/steampunk.png"
    "bluelight_glasses_*.png"  = "$eyewear_dir/bluelight.png"
    "hexagonal_glasses_*.png"  = "$eyewear_dir/hexagonal.png"
    "sample_face_male_*.png"   = "$faces_dir/face_male.png"
    "sample_face_female_*.png" = "$faces_dir/face_female.png"
}

foreach ($pattern in $assets.Keys) {
    $src = Get-ChildItem -Path "$brain_dir/$pattern" | Select-Object -First 1
    if ($src) {
        Copy-Item $src.FullName $assets[$pattern] -Force
        Write-Host "    Copied $($assets[$pattern])"
    }
}

# ── 2. Process Eyewear (Remove white background) ───────────
Write-Host "    Processing eyewear (transparency) ..." -ForegroundColor Yellow
$python_snippet = @'
import os
from PIL import Image

def make_transparent(img_path):
    try:
        img = Image.open(img_path).convert("RGBA")
        datas = img.getdata()
        newData = []
        for item in datas:
            # If it's very white, make it transparent
            if item[0] > 240 and item[1] > 240 and item[2] > 240:
                newData.append((255, 255, 255, 0))
            else:
                newData.append(item)
        img.putdata(newData)
        img.save(img_path)
    except Exception as e:
        print(f"Error processing {img_path}: {e}")

eyewear_dir = "assets/eyewear"
if os.path.exists(eyewear_dir):
    for f in os.listdir(eyewear_dir):
        if f.endswith(".png"):
            make_transparent(os.path.join(eyewear_dir, f))
'@

& .\venv\Scripts\python.exe -c $python_snippet

Write-Host "    Dataset ready!" -ForegroundColor Green
