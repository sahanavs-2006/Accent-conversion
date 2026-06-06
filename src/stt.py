"""
DP6 – Accent Shift: Emotion-Preserving Accent Conversion
Speech-To-Text (STT) Module

This script loads an audio file (data/sample.wav) and converts the speech
into text using the SpeechRecognition library. It is designed to be lightweight,
explainable, and run on any standard laptop without requiring LLMs, OpenAI,
or Generative AI pipelines.

Requirements:
    pip install SpeechRecognition
"""

import os
import sys

# Attempt to import SpeechRecognition; print helpful install steps if it's missing
try:
    import speech_recognition as sr
except ImportError:
    print("Error: The 'speech_recognition' library is not installed.")
    print("Please install it by running:")
    print("    pip install SpeechRecognition")
    sys.exit(1)

def run_speech_to_text(audio_path):
    """
    Loads an audio file and converts the speech to text using Google's free
    Web Speech API (a classic acoustic-phonetic/hidden Markov model ASR system,
    not a generative AI or LLM-based model).
    """
    
    # 1. Verify that the audio file exists
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at '{audio_path}'")
        print("Please ensure you have placed your audio file in the correct directory.")
        return None
        
    print(f"Loading audio file: {audio_path}...")
    
    # 2. Initialize the Recognizer class
    recognizer = sr.Recognizer()
    
    # 3. Load the audio file into memory
    try:
        with sr.AudioFile(audio_path) as source:
            print("Reading audio data...")
            audio_data = recognizer.record(source)
    except Exception as e:
        print(f"Error reading the audio file: {e}")
        return None

    # 4. Perform speech-to-text translation
    print("Converting speech to text (this may take a few seconds)...")
    try:
        recognized_text = recognizer.recognize_google(audio_data, language="en-US")
        
        print("\n" + "="*45)
        print("RECOGNIZED TEXT:")
        print("="*45)
        print(recognized_text)
        print("="*45 + "\n")
        return recognized_text
        
    # 5. Handle potential errors gracefully
    except sr.UnknownValueError:
        print("Error: Speech Recognition could not understand the audio.")
        return None
        
    except sr.RequestError as e:
        print(f"Error: Could not request results from the speech recognition service; {e}")
        return None
        
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None

if __name__ == "__main__":
    SAMPLE_AUDIO = "data/sample.wav"
    run_speech_to_text(SAMPLE_AUDIO)
