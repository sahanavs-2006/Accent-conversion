"""
Accent Shift Analysis Pipeline

This script orchestrates the entire accent analysis workflow:
1. Extract features from sample audio
2. Compare against reference accents
3. Predict accent and emotion
"""

import os
import sys

def check_reference_files():
    """Check if reference files exist."""
    reference_dir = "data/reference"
    accents = ["american", "indian", "british"]
    
    total_files = 0
    for accent in accents:
        accent_path = os.path.join(reference_dir, accent)
        if os.path.exists(accent_path):
            files = [f for f in os.listdir(accent_path) if f.endswith('.wav')]
            count = len(files)
            total_files += count
            print(f"  {accent.capitalize():10s}: {count} files")
        else:
            print(f"  {accent.capitalize():10s}: MISSING")
    
    return total_files > 0

def main():
    print("\n===== ACCENT SHIFT ANALYSIS PIPELINE =====\n")
    
    # Step 1: Check reference files
    print("Step 1: Checking reference files...")
    if not check_reference_files():
        print("\n⚠️  No reference files found!")
        print("Please populate data/reference/ folders first:")
        print("  - data/reference/american/")
        print("  - data/reference/indian/")
        print("  - data/reference/british/")
        print("\nRun: python src/REFERENCE_SETUP.py")
        return
    
    # Step 2: Load and analyze sample
    print("\n\nStep 2: Analyzing sample audio...")
    sample_path = "data/sample.wav"
    
    if not os.path.exists(sample_path):
        print(f"✗ Error: {sample_path} not found")
        return
    
    # Step 3: Run accent analyzer
    print("\n\nStep 3: Comparing against reference accents...")
    print("=" * 50)
    
    # Import and run accent analyzer
    try:
        from accent_analyzer import analyze_accent
        analyze_accent(sample_path)
    except ImportError:
        print("Error: Could not import accent_analyzer")
        print("Make sure src/accent_analyzer.py exists")
        return
    
    print("\n" + "=" * 50)
    print("\n✓ Analysis complete!")
    print("\nNext steps:")
    print("  1. Review the accent prediction above")
    print("  2. For conversion, use: python src/accent_converter.py")

if __name__ == "__main__":
    main()
