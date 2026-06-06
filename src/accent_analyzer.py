import librosa
import numpy as np
import os

def extract_features(audio_path):
    """Extract acoustic features from an audio file."""
    try:
        y, sr = librosa.load(audio_path, sr=None)
        
        # Pitch
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=50,
            fmax=300,
            sr=sr
        )
        valid_f0 = f0[~np.isnan(f0)]
        mean_pitch = np.mean(valid_f0) if len(valid_f0) > 0 else 0
        
        # Energy
        rms = librosa.feature.rms(y=y)[0]
        mean_energy = np.mean(rms)
        
        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mean_mfcc = np.mean(mfcc, axis=1)
        
        # Spectral centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        mean_spectral_centroid = np.mean(spectral_centroid)
        
        return {
            'mean_pitch': mean_pitch,
            'mean_energy': mean_energy,
            'mean_mfcc': mean_mfcc,
            'mean_spectral_centroid': mean_spectral_centroid
        }
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def euclidean_distance(f1, f2):
    """Calculate Euclidean distance between two feature vectors."""
    # Combine all features into a single vector
    v1 = np.concatenate([
        [f1['mean_pitch']],
        [f1['mean_energy']],
        f1['mean_mfcc'],
        [f1['mean_spectral_centroid']]
    ])
    
    v2 = np.concatenate([
        [f2['mean_pitch']],
        [f2['mean_energy']],
        f2['mean_mfcc'],
        [f2['mean_spectral_centroid']]
    ])
    
    return np.linalg.norm(v1 - v2)

def analyze_accent(sample_audio_path):
    """Analyze accent of sample audio against reference sets."""
    
    reference_dir = "data/reference"
    accents = ["american", "indian", "british"]
    
    # Extract features from sample
    sample_features = extract_features(sample_audio_path)
    if sample_features is None:
        print("Failed to extract features from sample audio")
        return
    
    print("\n===== ACCENT ANALYZER =====")
    print(f"Sample: {sample_audio_path}")
    
    accent_scores = {}
    
    # Compare against each accent
    for accent in accents:
        accent_path = os.path.join(reference_dir, accent)
        
        if not os.path.exists(accent_path):
            print(f"Warning: {accent_path} not found")
            continue
        
        # Get all WAV files in accent folder
        wav_files = [f for f in os.listdir(accent_path) if f.endswith('.wav')]
        
        if len(wav_files) == 0:
            print(f"Warning: No WAV files found in {accent_path}")
            continue
        
        distances = []
        for wav_file in wav_files:
            ref_path = os.path.join(accent_path, wav_file)
            ref_features = extract_features(ref_path)
            
            if ref_features is not None:
                dist = euclidean_distance(sample_features, ref_features)
                distances.append(dist)
        
        if distances:
            avg_distance = np.mean(distances)
            accent_scores[accent] = avg_distance
            print(f"{accent.capitalize():10s}: {avg_distance:.4f}")
    
    # Find closest accent
    if accent_scores:
        closest_accent = min(accent_scores, key=accent_scores.get)
        print(f"\nPredicted Accent: {closest_accent.upper()}")
    else:
        print("No reference files available for comparison")

if __name__ == "__main__":
    sample_path = "data/sample.wav"
    analyze_accent(sample_path)
