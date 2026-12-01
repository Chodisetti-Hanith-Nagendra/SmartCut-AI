"""
SmartCut AI - Environment and Model Verification Script
Validates imports, versions, and tests U2-Net CPU session initialization.
"""

import sys
import time

def verify_all():
    print("--- 1. Testing Library Imports & Versions ---")
    try:
        import streamlit
        print(f"[OK] Streamlit: {streamlit.__version__}")
    except Exception as e:
        print(f"[FAIL] Streamlit import failed: {e}")
        return False

    try:
        import rembg
        print(f"[OK] rembg: {rembg.__version__}")
    except Exception as e:
        print(f"[FAIL] rembg import failed: {e}")
        return False

    try:
        import PIL
        print(f"[OK] Pillow: {PIL.__version__}")
    except Exception as e:
        print(f"[FAIL] Pillow import failed: {e}")
        return False

    try:
        import numpy
        print(f"[OK] NumPy: {numpy.__version__}")
    except Exception as e:
        print(f"[FAIL] NumPy import failed: {e}")
        return False

    try:
        import onnxruntime
        print(f"[OK] ONNX Runtime: {onnxruntime.__version__}")
        providers = onnxruntime.get_available_providers()
        print(f"[OK] ONNX Available Execution Providers: {providers}")
    except Exception as e:
        print(f"[FAIL] ONNX Runtime import failed: {e}")
        return False

    print("\n--- 2. Testing U2-Net CPU Session Initialization ---")
    print("Initializing rembg.new_session('u2net')... (Downloading model if first run)")
    start_time = time.time()
    try:
        session = rembg.new_session("u2net")
        elapsed = time.time() - start_time
        print(f"[SUCCESS] U2-Net CPU Session initialized successfully in {elapsed:.2f}s!")
        print(f"[INFO] Model Session Class: {session.__class__.__name__}")
        return True
    except Exception as e:
        print(f"[FAIL] Failed to initialize U2-Net session: {e}")
        return False

if __name__ == "__main__":
    success = verify_all()
    if not success:
        sys.exit(1)
