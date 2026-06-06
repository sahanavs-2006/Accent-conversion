"""
DP6 - Accent Shift: Analysis Pipeline
Orchestrates accent feature extraction and comparison against reference audio sets.
"""

import os
import sys


def check_reference_files():
    """Check if reference WAV files exist under data/reference/."""
    reference_dir = "data/reference"
    accents = ["american", "indian", "british"]

    total_files = 0
    for accent in accents:
        accent_path = os.path.join(reference_dir, accent)
        if os.path.exists(accent_path):
            files = [f for f in os.listdir(accent_path) if f.endswith(".wav")]
            count = len(files)
            total_files += count
            print(f"  {accent.capitalize():10s}: {count} file(s)")
        else:
            print(f"  {accent.capitalize():10s}: folder not found")

    return total_files > 0


def main():
    print("\n===== ACCENT SHIFT ANALYSIS PIPELINE =====\n")

    # Step 1: Check reference files
    print("Step 1: Checking reference files...")
    if not check_reference_files():
        print("\nNo reference files found.")
        print("Please add WAV samples to:")
        print("  - data/reference/american/")
        print("  - data/reference/indian/")
        print("  - data/reference/british/")
        return

    # Step 2: Verify sample audio exists
    print("\nStep 2: Checking sample audio...")
    sample_path = "data/sample.wav"
    if not os.path.exists(sample_path):
        print(f"Error: {sample_path} not found")
        return
    print(f"  Found: {sample_path}")

    # Step 3: Run accent analyzer
    print("\nStep 3: Comparing against reference accents...")
    print("=" * 50)
    try:
        from accent_analyzer import analyze_accent
        analyze_accent(sample_path)
    except ImportError:
        print("Error: Could not import accent_analyzer.py")
        return

    print("\n" + "=" * 50)
    print("\nAnalysis complete.")
    print("To convert accent, run: python src/full_pipeline.py")


if __name__ == "__main__":
    main()
