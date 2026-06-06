"""
DP6 – Accent Shift: MP3 → WAV Batch Converter
================================================
Converts all MP3 files inside the /results folder to lossless WAV format.

Why WAV over MP3?
  - WAV is uncompressed (lossless) → no data loss during re-encoding
  - librosa & acoustic analysis tools work natively with WAV
  - WAV preserves the full sample resolution (16-bit PCM, 22050 Hz)

Usage:
    python convert_mp3_to_wav.py
"""

import os
import librosa
import soundfile as sf

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
WAV_SUBDIR  = os.path.join(os.path.dirname(__file__), "data", "wav_converted")

def convert_mp3_to_wav(mp3_path: str, wav_path: str, target_sr: int = 22050) -> bool:
    """
    Load an MP3 file with librosa and save it as a 16-bit PCM WAV file.

    Parameters
    ----------
    mp3_path  : str  – Path to the source .mp3 file.
    wav_path  : str  – Destination path for the output .wav file.
    target_sr : int  – Target sample rate (default 22050 Hz — standard for analysis).

    Returns
    -------
    bool – True if successful, False on error.
    """
    try:
        # librosa decodes MP3 → float32 numpy array, resampled to target_sr
        y, sr = librosa.load(mp3_path, sr=target_sr, mono=True)

        # soundfile writes as 16-bit PCM WAV (lossless)
        sf.write(wav_path, y, sr, subtype="PCM_16")
        return True
    except Exception as e:
        print(f"  [FAIL] ERROR converting {os.path.basename(mp3_path)}: {e}")
        return False


def main():
    if not os.path.isdir(RESULTS_DIR):
        print(f"Results directory not found: {RESULTS_DIR}")
        return

    # Collect all MP3 files in /results (non-recursive)
    mp3_files = [f for f in os.listdir(RESULTS_DIR) if f.lower().endswith(".mp3")]

    if not mp3_files:
        print("No MP3 files found in the /results directory.")
        return

    os.makedirs(WAV_SUBDIR, exist_ok=True)

    print("=" * 60)
    print("  MP3 -> WAV BATCH CONVERTER")
    print(f"  Source : {RESULTS_DIR}")
    print(f"  Output : {WAV_SUBDIR}")
    print("=" * 60)
    print(f"  Found {len(mp3_files)} MP3 file(s) to convert.")
    print()

    success_count = 0
    fail_count    = 0

    for mp3_file in sorted(mp3_files):
        mp3_path  = os.path.join(RESULTS_DIR, mp3_file)
        wav_name  = os.path.splitext(mp3_file)[0] + ".wav"
        wav_path  = os.path.join(WAV_SUBDIR, wav_name)

        # Get original file size for comparison
        mp3_size_kb = os.path.getsize(mp3_path) / 1024

        print(f"  Converting: {mp3_file}  [{mp3_size_kb:.1f} KB]")

        if convert_mp3_to_wav(mp3_path, wav_path):
            wav_size_kb = os.path.getsize(wav_path) / 1024
            ratio       = wav_size_kb / mp3_size_kb
            print(f"  [OK] Saved  : {wav_name}  [{wav_size_kb:.1f} KB]  (x{ratio:.1f} larger than MP3)")
            print()
            success_count += 1
        else:
            fail_count += 1

    print("=" * 60)
    print(f"  Done! Converted: {success_count} OK  |  Failed: {fail_count}")
    print(f"  WAV files saved to: {WAV_SUBDIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
