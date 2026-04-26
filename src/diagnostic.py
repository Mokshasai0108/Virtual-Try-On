
import sys
from pathlib import Path
from PIL import Image
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from face_processor import FaceProcessor
    from eyewear_aligner import EyewearAligner
    from tryon_system import EyewearTryOnSystem
    
    print("Testing FaceProcessor...")
    fp = FaceProcessor()
    
    print("Testing EyewearAligner...")
    ea = EyewearAligner()
    
    print("Testing System Initialization...")
    system = EyewearTryOnSystem(use_diffusion=False)
    
    print("✓ Basic imports and init successful.")
    
except Exception as e:
    print(f"FAILED during init: {e}")
    import traceback
    traceback.print_exc()
