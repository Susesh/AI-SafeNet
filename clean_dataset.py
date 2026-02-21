"""
Script to identify and remove corrupted images from the dataset
"""
import os
from PIL import Image
from pathlib import Path

def check_image(filepath):
    """Check if an image file is valid"""
    try:
        img = Image.open(filepath)
        img.verify()  # Verify it's a valid image
        img = Image.open(filepath)  # Reopen for actual loading
        img.load()  # Load the image data
        return True
    except Exception as e:
        print(f"Corrupted image found: {filepath} - {str(e)}")
        return False

def clean_dataset(directory):
    """Remove corrupted images from a directory"""
    corrupted = []
    valid = 0
    
    print(f"\nChecking images in {directory}...")
    
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            filepath = os.path.join(directory, filename)
            if check_image(filepath):
                valid += 1
            else:
                corrupted.append(filepath)
    
    print(f"Found {valid} valid images")
    print(f"Found {len(corrupted)} corrupted images")
    
    if corrupted:
        response = input(f"\nDelete {len(corrupted)} corrupted images? (y/n): ")
        if response.lower() == 'y':
            for filepath in corrupted:
                try:
                    os.remove(filepath)
                    print(f"Deleted: {filepath}")
                except Exception as e:
                    print(f"Error deleting {filepath}: {e}")
            print(f"\nCleaned {len(corrupted)} corrupted images")
        else:
            print("Corrupted images not deleted")
    
    return len(corrupted), valid

if __name__ == "__main__":
    print("=" * 60)
    print("Dataset Cleaning Tool")
    print("=" * 60)
    
    real_dir = "dataset/real_faces"
    ai_dir = "dataset/ai_faces"
    
    if os.path.exists(real_dir):
        print(f"\n{'='*60}")
        print("Checking REAL FACES directory")
        print(f"{'='*60}")
        clean_dataset(real_dir)
    
    if os.path.exists(ai_dir):
        print(f"\n{'='*60}")
        print("Checking AI FACES directory")
        print(f"{'='*60}")
        clean_dataset(ai_dir)
    
    print("\n" + "=" * 60)
    print("Dataset cleaning complete!")
    print("=" * 60)

