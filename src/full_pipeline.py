"""
DP6 – Accent Shift: Emotion-Preserving Accent Conversion
Full Orchestration Pipeline Script

This script combines the acoustic analysis, speech-to-text transcription,
and accent conversion (via text-to-speech synthesis) into a single unified
workflow.

Architecture:
1. Analysis: Computes pitch contours and energy thresholds of the original WAV audio.
2. Transcription: Translates the spoken WAV audio into text using standard ASR.
3. Interaction: Prompts the user to pick a target accent.
4. Synthesis: Generates the target accented speech containing the same words using edge-tts
   and saves the output using a unique timestamped filename.
"""

import os
import sys
import numpy as np
import librosa
from datetime import datetime

# Add the script's directory (src) to sys.path to ensure local imports work smoothly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 1. Import TTS converter function
try:
    from tts_converter import convert_text_to_speech
except ImportError:
    print("Error: Could not import convert_text_to_speech from tts_converter.py")
    sys.exit(1)

# 2. Import SpeechRecognition for the STT step
try:
    import speech_recognition as sr
except ImportError:
    print("Error: The 'speech_recognition' library is not installed.")
    print("Please run: pip install SpeechRecognition")
    sys.exit(1)


def analyze_original_audio(audio_path):
    """
    Performs acoustic feature extraction (pitch, energy) and predicts emotion.
    Reuses the exact logical flow and thresholds from src/analyzer.py.
    
    Parameters:
        audio_path (str): Path to the WAV audio file.
        
    Returns:
        dict: A dictionary of calculated acoustic metrics and the predicted emotion.
    """
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at '{audio_path}'")
        return None

    # Load audio using librosa
    y, sr_rate = librosa.load(audio_path, sr=None)

    # Pitch tracking using pYIN (probabilistic Yin algorithm)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=50,
        fmax=300,
        sr=sr_rate
    )
    valid_f0 = f0[~np.isnan(f0)]

    # Compute pitch metrics
    mean_pitch = np.mean(valid_f0) if len(valid_f0) > 0 else 0
    max_pitch = np.max(valid_f0) if len(valid_f0) > 0 else 0
    min_pitch = np.min(valid_f0) if len(valid_f0) > 0 else 0

    # Energy tracking (Root Mean Square)
    rms = librosa.feature.rms(y=y)[0]
    mean_energy = np.mean(rms)

    # Emotion classification (Rule-based heuristics from analyzer.py)
    emotion = "Neutral"
    if mean_pitch > 220 and mean_energy > 0.04:
        emotion = "Happy/Excited"
    elif mean_pitch < 180 and mean_energy < 0.03:
        emotion = "Sad"
    elif mean_energy > 0.07:
        emotion = "Angry"

    return {
        'mean_pitch': mean_pitch,
        'max_pitch': max_pitch,
        'min_pitch': min_pitch,
        'mean_energy': mean_energy,
        'emotion': emotion
    }


def transcribe_audio(audio_path):
    """
    Transcribes audio speech to text using Google Web Speech API.
    Mimics the logic inside src/stt.py and returns the text string.
    
    Parameters:
        audio_path (str): Path to the WAV audio file.
        
    Returns:
        str: Transcribed text or an error message.
    """
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
        recognized_text = recognizer.recognize_google(audio_data, language="en-US")
        return recognized_text
    except sr.UnknownValueError:
        return "[Error: Speech was not clear enough to transcribe]"
    except sr.RequestError as e:
        return f"[Error: Connection error to speech service: {e}]"
    except Exception as e:
        return f"[Error: Unexpected error during transcription: {e}]"


def run_pipeline():
    audio_path = "data/sample.wav"
    results_dir = "results"
    
    # --- STEP 1: Acoustic Analysis ---
    print("Running original audio analysis...")
    analysis = analyze_original_audio(audio_path)
    if not analysis:
        return

    # --- STEP 2: Speech-to-Text ---
    print("Transcribing speech to text...")
    transcription = transcribe_audio(audio_path)

    # --- STEP 3: User Interaction ---
    print("\nTarget Accents Available:")
    print("  1. american")
    print("  2. british")
    print("  3. indian")
    print("  4. japanese")
    
    selected_accent = ""
    
    # Keep asking until the user provides a valid selection
    while True:
        user_input = input("\nEnter target accent (or type 1, 2, 3, 4): ").strip().lower()
        if user_input == "1" or user_input == "american":
            selected_accent = "american"
            break
        elif user_input == "2" or user_input == "british":
            selected_accent = "british"
            break
        elif user_input == "3" or user_input == "indian":
            selected_accent = "indian"
            break
        elif user_input == "4" or user_input == "japanese":
            selected_accent = "japanese"
            break
        else:
            print("Invalid selection. Please choose 'american', 'british', 'indian', or 'japanese'.")

    # --- STEP 4: Accent Conversion (with unique Timestamp) ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"{selected_accent}_{timestamp}.mp3"
    output_path = os.path.join(results_dir, output_filename)
    
    print(f"\nGenerating synthesized audio...")
    success = convert_text_to_speech(transcription, selected_accent, output_path, emotion=analysis['emotion'])
    
    if not success:
        print("Error: Accent conversion failed.")
        return

    # --- STEP 5: Final Consolidated Report ---
    print("\n" + "="*50)
    print("===== ORIGINAL AUDIO ANALYSIS =====")
    print("="*50)
    print(f"Mean Pitch:        {analysis['mean_pitch']:.2f} Hz")
    print(f"Max Pitch:         {analysis['max_pitch']:.2f} Hz")
    print(f"Min Pitch:         {analysis['min_pitch']:.2f} Hz")
    print(f"Mean Energy:       {analysis['mean_energy']:.4f}")
    print(f"Predicted Emotion: {analysis['emotion']}")
    print()
    print("="*50)
    print("===== SPEECH TO TEXT =====")
    print("="*50)
    print(f"Recognized Text:   {transcription}")
    print()
    print("="*50)
    print("===== CONVERSION =====")
    print("="*50)
    print(f"Target Accent:     {selected_accent.capitalize()}")
    print(f"Output File:       {output_path}")
    print("="*50 + "\n")


if __name__ == "__main__":
    run_pipeline()
