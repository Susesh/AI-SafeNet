"""
Quick script to check training status
"""
import os
from pathlib import Path

print("=" * 60)
print("Training Status Check")
print("=" * 60)

model_path = Path("models/ai_face_detector.keras")
history_path = Path("models/training_history.png")

if model_path.exists():
    model_size = model_path.stat().st_size / (1024 * 1024)  # MB
    mod_time = model_path.stat().st_mtime
    from datetime import datetime
    mod_time_str = datetime.fromtimestamp(mod_time).strftime("%Y-%m-%d %H:%M:%S")
    
    print("✓ Training COMPLETED!")
    print(f"  Model file: {model_path}")
    print(f"  Size: {model_size:.2f} MB")
    print(f"  Last modified: {mod_time_str}")
    
    if history_path.exists():
        print(f"  Training history plot: ✓ Found")
    else:
        print(f"  Training history plot: ✗ Not found")
else:
    print("✗ Training NOT completed yet")
    print("  Model file not found")
    print("  Training may still be in progress...")
    print("\nTo check if training is running:")
    print("  - Look for Python processes in Task Manager")
    print("  - Or wait a few minutes and run this script again")

print("=" * 60)

