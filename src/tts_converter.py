"""
DP6 – Accent Shift: Emotion-Preserving Accent Conversion
Text-to-Speech (TTS) Converter Module

Lightweight text-to-speech system using Microsoft Edge neural voices.
This script maps user-friendly accent choices (American, British, Indian) to
high-quality Microsoft Edge neural voices and exports the audio as MP3 files.

Requirements:
    pip install edge-tts
"""

import os
import sys
import asyncio

# Attempt to import edge_tts; print help instructions if not found
try:
    import edge_tts
except ImportError:
    print("Error: The 'edge-tts' library is not installed.")
    print("Please install it by running:")
    print("    pip install edge-tts")
    sys.exit(1)

def convert_text_to_speech(text, accent, output_file, emotion=None):
    """
    Converts a text string to speech with a specified accent and saves it as an audio file.
    
    Parameters:
        text (str): The text phrase to synthesize.
        accent (str): The target accent name ('american', 'british', 'indian').
        output_file (str): The relative or absolute path where the output file should be saved.
        emotion (str, optional): The emotion to adjust the speech rate.
        
    Returns:
        bool: True if generation was successful, False otherwise.
    """
    
    # 0. Check for empty or blank text
    if not text or not text.strip():
        print("Error: Input text is empty. Cannot synthesize speech.")
        return False

    # 1. Define friendly-name to Microsoft Edge neural voice mapping
    # - en-US-GuyNeural: High-quality American voice
    # - en-GB-RyanNeural: High-quality British voice
    # - en-IN-PrabhatNeural: High-quality Indian voice
    # - ja-JP-KeitaNeural: High-quality Japanese English voice
    voice_map = {
        "american": "en-US-GuyNeural",
        "british": "en-GB-RyanNeural",
        "indian": "en-IN-PrabhatNeural",
        "japanese": "ja-JP-KeitaNeural"
    }
    
    # 2. Normalize and check the accent parameter
    accent_clean = str(accent).strip().lower()
    
    if accent_clean not in voice_map:
        print(f"Error: Invalid accent '{accent}' requested.")
        print(f"Supported accents are: {', '.join(voice_map.keys())}")
        return False
        
    target_voice = voice_map[accent_clean]
    
    # 3. Create the output directory if it doesn't already exist (e.g., results/)
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
    # 4. Map emotion to speed (rate), pitch (prosody), and volume (voice intensity) adjustments
    # Happy/Excited -> rate: +15%, pitch: +10Hz, volume: +0%
    # Sad           -> rate: -15%, pitch: -10Hz, volume: -20%
    # Angry         -> rate: +10%, pitch: +0Hz,  volume: +30%
    # Neutral/Other -> rate: +0%,  pitch: +0Hz,  volume: +0%
    emotion_clean = str(emotion).strip().lower() if emotion else "neutral"
    
    rate_map = {
        "happy": "+15%",
        "happy/excited": "+15%",
        "sad": "-25%",
        "angry": "+15%",
        "neutral": "+0%"
    }
    
    pitch_map = {
        "happy": "+10Hz",
        "happy/excited": "+10Hz",
        "sad": "-20Hz",
        "angry": "+25Hz",
        "neutral": "+0Hz"
    }
    
    volume_map = {
        "happy": "+0%",
        "happy/excited": "+0%",
        "sad": "-35%",
        "angry": "+50%",
        "neutral": "+0%"
    }
    
    rate = rate_map.get(emotion_clean, "+0%")
    pitch = pitch_map.get(emotion_clean, "+0Hz")
    volume = volume_map.get(emotion_clean, "+0%")

    print(f"Converting: \"{text}\"")
    print(f"Accent:     {accent_clean.capitalize()} ({target_voice})")
    print(f"Using voice: {target_voice}")
    print(f"Emotion:    {emotion_clean.capitalize()} (Rate: {rate}, Pitch: {pitch}, Volume: {volume})")
    print(f"Saving to:  {output_file}...")

    # 5. edge-tts operates asynchronously. We define a helper coroutine to communicate with the service.
    async def _async_generate():
        communicate = edge_tts.Communicate(text, target_voice, rate=rate, pitch=pitch, volume=volume)
        await communicate.save(output_file)
        
    # 6. Run the asynchronous loop. To support environments with running loops (like Streamlit),
    # we run the coroutine in a separate background thread with a dedicated event loop.
    try:
        import threading
        
        result = [None]
        exception = [None]
        
        def run_in_new_loop():
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(_async_generate())
                result[0] = True
            except Exception as e:
                exception[0] = e
                result[0] = False
            finally:
                try:
                    loop.close()
                except Exception:
                    pass
                    
        thread = threading.Thread(target=run_in_new_loop)
        thread.start()
        thread.join()
        
        if exception[0] is not None:
            raise exception[0]
            
        if result[0]:
            print(f"SUCCESS: Speech successfully synthesized and saved to {output_file}\n")
            return True
        return False
    except Exception as e:
        import traceback
        error_msg = traceback.format_exc()
        try:
            os.makedirs("results", exist_ok=True)
            with open("results/error_log.txt", "w", encoding="utf-8") as f_err:
                f_err.write(error_msg)
        except Exception:
            pass
        traceback.print_exc(file=sys.stderr)
        print(f"ERROR: Failed to generate speech. Error: {e}\n", file=sys.stderr)
        return False

if __name__ == "__main__":
    # Test text
    test_phrase = "I can't park my car near the water because the garage is already full."
    
    print("="*60)
    print("TESTING TEXT-TO-SPEECH (TTS) CONVERTER")
    print("="*60)
    
    # Run tests for all supported accents
    convert_text_to_speech(test_phrase, "american", "results/american_output.mp3")
    convert_text_to_speech(test_phrase, "british", "results/british_output.mp3")
    convert_text_to_speech(test_phrase, "indian", "results/indian_output.mp3")
    convert_text_to_speech(test_phrase, "japanese", "results/japanese_output.mp3")
    
    # Test error handling with an invalid accent
    print("Testing invalid accent error handling:")
    convert_text_to_speech(test_phrase, "australian", "results/invalid_output.mp3")
    
    print("Testing complete.")
