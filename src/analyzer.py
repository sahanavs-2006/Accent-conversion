import librosa
import numpy as np

def analyze_speech_audio(audio_path):
    """
    Performs speech analysis on the given audio path.
    Returns:
        y (np.ndarray): Audio time series.
        sr (int): Sampling rate of y.
        mean_pitch (float): Mean vocal pitch.
        max_pitch (float): Max vocal pitch.
        min_pitch (float): Min vocal pitch.
        mean_energy (float): Mean RMS energy.
        max_energy (float): Max RMS energy.
        emotion (str): Rule-based predicted emotion.
        f0 (np.ndarray): Pitch contour tracking values.
        rms (np.ndarray): Frame-level energy contour values.
    """
    y, sr = librosa.load(audio_path, sr=None)

    # Pitch
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=50,
        fmax=300,
        sr=sr
    )

    # Remove NaN values
    valid_f0 = f0[~np.isnan(f0)]

    mean_pitch = np.mean(valid_f0) if len(valid_f0) > 0 else 0
    max_pitch = np.max(valid_f0) if len(valid_f0) > 0 else 0
    min_pitch = np.min(valid_f0) if len(valid_f0) > 0 else 0

    # Energy
    rms = librosa.feature.rms(y=y)[0]

    mean_energy = np.mean(rms)
    max_energy = np.max(rms)

    emotion = "Neutral"

    if mean_pitch > 220 and mean_energy > 0.04:
        emotion = "Happy/Excited"
    elif mean_pitch < 180 and mean_energy < 0.03:
        emotion = "Sad"
    elif mean_energy > 0.07:
        emotion = "Angry"

    return y, sr, mean_pitch, max_pitch, min_pitch, mean_energy, max_energy, emotion, f0, rms

if __name__ == "__main__":
    audio_path = "data/sample.wav"
    y, sr, mean_pitch, max_pitch, min_pitch, mean_energy, max_energy, emotion, f0, rms = analyze_speech_audio(audio_path)
    
    print("\n===== SPEECH ANALYSIS =====")
    print(f"Mean Pitch : {mean_pitch:.2f} Hz")
    print(f"Max Pitch  : {max_pitch:.2f} Hz")
    print(f"Min Pitch  : {min_pitch:.2f} Hz")

    print(f"Mean Energy: {mean_energy:.4f}")
    print(f"Max Energy : {max_energy:.4f}")
    
    print(f"Predicted Emotion: {emotion}")
