import os
import sys
import numpy as np
import librosa
import soundfile as sf
import asyncio
import edge_tts

# Define sentences and their corresponding emotion parameters
sentences = [
    ("Hello everyone.", "+0%", "+0Hz", "+0%"),                          # Neutral
    ("I am very happy today!", "+15%", "+10Hz", "+0%"),                 # Happy
    ("But unfortunately, we lost the first match.", "-25%", "-20Hz", "-35%"), # Sad
    ("Still, I believe we can win tomorrow!", "+15%", "+10Hz", "+0%")   # Excited (Happy/Excited mapping)
]

accents = {
    "american": "en-US-GuyNeural",
    "british": "en-GB-RyanNeural",
    "indian": "en-IN-PrabhatNeural",
    "japanese": "ja-JP-KeitaNeural"
}

async def generate_segment(text, voice, rate, pitch, volume, output_path):
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume)
    await communicate.save(output_path)

def main():
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    print("="*60)
    # Print clear progress header
    print("GENERATING MIXED EMOTION WAVES FOR ALL ACCENTS")
    print("="*60)
    
    for accent_name, voice_id in accents.items():
        print(f"\n>>> Processing Accent: {accent_name.upper()} ({voice_id})")
        temp_files = []
        
        # 1. Synthesize segments
        for i, (text, rate, pitch, volume) in enumerate(sentences):
            temp_path = f"temp_{accent_name}_{i}.mp3"
            temp_files.append(temp_path)
            print(f"  - Synthesizing sentence {i+1}/4: Rate={rate}, Pitch={pitch}, Vol={volume}")
            asyncio.run(generate_segment(text, voice_id, rate, pitch, volume, temp_path))
            
        # 2. Concatenate segment arrays
        audio_segments = []
        sr = None
        
        for temp_path in temp_files:
            if os.path.exists(temp_path):
                y, current_sr = librosa.load(temp_path, sr=None)
                if sr is None:
                    sr = current_sr
                audio_segments.append(y)
                # Add 0.3s pause between sentences
                silence = np.zeros(int(0.3 * sr))
                audio_segments.append(silence)
                
        if audio_segments:
            # Drop the final silence pad
            audio_segments = audio_segments[:-1]
            y_combined = np.concatenate(audio_segments)
            
            output_file = os.path.join(results_dir, f"mixed_emotion_{accent_name}.wav")
            sf.write(output_file, y_combined, sr)
            print(f"SUCCESS: Created combined voice file: {output_file}")
            
        # 3. Clean up temporary segment files
        for temp_path in temp_files:
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    print("\n" + "="*60)
    print("ALL COMBINED MIXED-EMOTION AUDIO FILES COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()
