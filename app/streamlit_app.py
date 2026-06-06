"""
DP6 – Accent Shift: Emotion-Preserving Accent Conversion
Streamlit Web Application Dashboard

A modern web interface for uploading audio, analyzing vocal features, 
extracting text, and executing accent conversions using Microsoft Edge neural voices.
"""

import os
import sys
import numpy as np
import librosa
import soundfile as sf
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime

# Configure modular paths to import original modules directly
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
sys.path.append(ROOT_DIR)
sys.path.append(SRC_DIR)

# Import reusable functions
try:
    from analyzer import analyze_speech_audio
    from stt import run_speech_to_text
    from tts_converter import convert_text_to_speech
except ImportError as e:
    st.error(f"Error importing modules: {e}. Ensure you are executing from the root directory.")

# ==============================================================================
# Helper Functions for Emotion Preservation Analysis
# ==============================================================================
def calculate_metrics(f0_orig, rms_orig, f0_conv, rms_conv):
    # Mean values
    mean_pitch_orig = np.mean(f0_orig[~np.isnan(f0_orig)]) if len(f0_orig[~np.isnan(f0_orig)]) > 0 else 0.0
    mean_pitch_conv = np.mean(f0_conv[~np.isnan(f0_conv)]) if len(f0_conv[~np.isnan(f0_conv)]) > 0 else 0.0
    mean_pitch_diff = abs(mean_pitch_orig - mean_pitch_conv)
    
    mean_energy_orig = np.mean(rms_orig)
    mean_energy_conv = np.mean(rms_conv)
    mean_energy_diff = abs(mean_energy_orig - mean_energy_conv)
    
    # Fill NaNs with 0
    f0_orig_clean = np.nan_to_num(f0_orig)
    f0_conv_clean = np.nan_to_num(f0_conv)
    rms_orig_clean = np.nan_to_num(rms_orig)
    rms_conv_clean = np.nan_to_num(rms_conv)
    
    # Align pitch via interpolation
    if len(f0_orig_clean) > 0 and len(f0_conv_clean) > 0:
        grid_orig = np.linspace(0, 1, len(f0_orig_clean))
        grid_conv = np.linspace(0, 1, len(f0_conv_clean))
        f0_conv_aligned = np.interp(grid_orig, grid_conv, f0_conv_clean)
    else:
        f0_conv_aligned = f0_orig_clean
        
    # Align energy via interpolation
    if len(rms_orig_clean) > 0 and len(rms_conv_clean) > 0:
        grid_orig = np.linspace(0, 1, len(rms_orig_clean))
        grid_conv = np.linspace(0, 1, len(rms_conv_clean))
        rms_conv_aligned = np.interp(grid_orig, grid_conv, rms_conv_clean)
    else:
        rms_conv_aligned = rms_orig_clean
        
    # Calculate correlation
    def get_corr(x, y):
        if np.std(x) == 0 or np.std(y) == 0:
            return 0.0
        corr = np.corrcoef(x, y)[0, 1]
        return float(corr) if not np.isnan(corr) else 0.0
        
    pitch_corr = get_corr(f0_orig_clean, f0_conv_aligned)
    energy_corr = get_corr(rms_orig_clean, rms_conv_aligned)
    
    # Normalize correlation to percentage: scale [-1, 1] to [0, 1]
    norm_pitch = (pitch_corr + 1.0) / 2.0
    norm_energy = (energy_corr + 1.0) / 2.0
    
    score = (norm_pitch + norm_energy) / 2.0 * 100.0
    score = max(0.0, min(100.0, score))
        
    return {
        'mean_pitch_orig': mean_pitch_orig,
        'mean_pitch_conv': mean_pitch_conv,
        'mean_pitch_diff': mean_pitch_diff,
        'mean_energy_orig': mean_energy_orig,
        'mean_energy_conv': mean_energy_conv,
        'mean_energy_diff': mean_energy_diff,
        'pitch_corr': pitch_corr,
        'energy_corr': energy_corr,
        'score': score,
        'f0_conv_aligned': f0_conv_aligned,
        'rms_conv_aligned': rms_conv_aligned
    }

# ==============================================================================
# Page Configuration
# ==============================================================================
st.set_page_config(
    page_title="DP6 – Accent Shift",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State Variables to prevent unnecessary regenerations
if "converted_audio_path" not in st.session_state:
    st.session_state.converted_audio_path = None
if "converted_audio_name" not in st.session_state:
    st.session_state.converted_audio_name = None
if "converted_accent_display" not in st.session_state:
    st.session_state.converted_accent_display = None
if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None
if "transcribed_text" not in st.session_state:
    st.session_state.transcribed_text = None
if "converted_f0" not in st.session_state:
    st.session_state.converted_f0 = None
if "converted_rms" not in st.session_state:
    st.session_state.converted_rms = None
if "converted_audio_path_analyzed" not in st.session_state:
    st.session_state.converted_audio_path_analyzed = None

# Custom Theme Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #3b82f6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #9ca3af;
        margin-top: 0px;
        margin-bottom: 25px;
    }
    .step-card {
        border-left: 4px solid #3b82f6;
        padding-left: 10px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# Sidebar UI: Workflow Overview
# ==============================================================================
with st.sidebar:
    st.markdown("# 🎙️ DP6 Accent Shift")
    st.divider()
    st.markdown("### Project Workflow")
    st.markdown("""
    <div class='step-card'><b>1. Upload Audio</b><br><small>Accepts WAV or MP3 speech input</small></div>
    <div class='step-card'><b>2. Analyze Speech</b><br><small>Extract parameters using Librosa</small></div>
    <div class='step-card'><b>3. Detect Emotion</b><br><small>Evaluate speech acoustics</small></div>
    <div class='step-card'><b>4. Speech-To-Text</b><br><small>Google Web ASR transcription</small></div>
    <div class='step-card'><b>5. Accent Conversion</b><br><small>Re-synthesize via Edge Neural TTS</small></div>
    <div class='step-card'><b>6. Generated Audio</b><br><small>Download MP3 result</small></div>
    """, unsafe_allow_html=True)
    st.divider()
    st.info("💡 Tip: Upload high-quality, single-speaker recordings for best conversion properties.")

# ==============================================================================
# Main Hero Section & Project Stats Banner
# ==============================================================================
st.markdown("<h1 class='main-title'>DP6 – Accent Shift</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Emotion-Preserving Accent Conversion</p>", unsafe_allow_html=True)

# Project Stats Banner
stat_col1, stat_col2, stat_col3 = st.columns(3)
stat_col1.metric("Supported Accents", "4")
stat_col2.metric("Emotion Classes", "4")
stat_col3.metric("Audio Formats", "WAV, MP3")

st.divider()

# ==============================================================================
# File Upload Handler
# ==============================================================================
uploaded_file = st.file_uploader("Upload original audio file (.wav or .mp3)", type=["wav", "mp3"])

if uploaded_file is not None:
    # Clear session state if file changes
    if st.session_state.last_uploaded_file != uploaded_file.name:
        st.session_state.last_uploaded_file = uploaded_file.name
        st.session_state.converted_audio_path = None
        st.session_state.converted_audio_name = None
        st.session_state.converted_accent_display = None
        st.session_state.transcribed_text = None
        st.session_state.converted_f0 = None
        st.session_state.converted_rms = None
        st.session_state.converted_audio_path_analyzed = None
        
    # Save the file temporarily to compute features and transcribe
    temp_dir = os.path.join(ROOT_DIR, "data", "temp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_filepath = os.path.join(temp_dir, uploaded_file.name)
    
    with open(temp_filepath, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    st.success(f"Successfully loaded file: **{uploaded_file.name}**")
    
    # Run Audio Analysis (Fix 2: Reusing analyze_speech_audio from analyzer.py)
    with st.spinner("Analyzing audio contours..."):
        try:
            y, sr_rate, mean_pitch, max_pitch, min_pitch, mean_energy, max_energy, emotion, f0, rms = analyze_speech_audio(temp_filepath)
            duration = len(y) / sr_rate
        except Exception as e:
            st.error(f"Failed to analyze audio properties: {e}")
            st.stop()

    # Layout Setup
    col_left, col_right = st.columns([1, 1], gap="large")

    # ==========================================================================
    # LEFT PANEL: Analysis Dashboard & Transcription
    # ==========================================================================
    with col_left:
        st.header("Original Audio Analysis")
        
        # Audio Player
        file_ext = os.path.splitext(uploaded_file.name)[1].lower()
        audio_mime = "audio/mpeg" if file_ext == ".mp3" else "audio/wav"
        st.audio(temp_filepath, format=audio_mime)
        st.caption(f"Filename: `{uploaded_file.name}` | Format: `{file_ext[1:].upper()}` | Duration: `{duration:.2f}s` | Sample Rate: `{sr_rate} Hz`")
        
        st.divider()
        
        # Metrics Panel (st.metric cards)
        st.subheader("Acoustic Dashboard")
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Mean Pitch", f"{mean_pitch:.2f} Hz")
        m_col2.metric("Max Pitch", f"{max_pitch:.2f} Hz")
        m_col3.metric("Min Pitch", f"{min_pitch:.2f} Hz")
        
        m_col4, m_col5 = st.columns(2)
        m_col4.metric("Mean Energy", f"{mean_energy:.4f}")
        m_col5.metric("Detected Emotion", emotion)
        
        st.divider()
        
        # Speech-to-Text Transcription
        st.subheader("Speech-To-Text")
        
        # Only run transcription if it hasn't been computed yet
        if st.session_state.transcribed_text is None:
            with st.spinner("Extracting transcription text..."):
                # SpeechRecognition only supports WAV/AIFF/FLAC natively.
                # If the uploaded file is MP3, convert it to a temp WAV first.
                stt_input_path = temp_filepath
                temp_wav_for_stt = None
                
                if file_ext == ".mp3":
                    try:
                        temp_wav_for_stt = os.path.join(temp_dir, "_stt_temp.wav")
                        y_stt, sr_stt = librosa.load(temp_filepath, sr=None, mono=True)
                        sf.write(temp_wav_for_stt, y_stt, sr_stt, subtype="PCM_16")
                        stt_input_path = temp_wav_for_stt
                    except Exception as e:
                        st.warning(f"Could not convert MP3 for transcription: {e}")
                
                transcribed_text_val = run_speech_to_text(stt_input_path)
                
                # Clean up the temp WAV file
                if temp_wav_for_stt and os.path.exists(temp_wav_for_stt):
                    try:
                        os.remove(temp_wav_for_stt)
                    except Exception:
                        pass
                
                if transcribed_text_val is None:
                    st.warning("Speech recognition could not recognize the speech. Please type the transcription manually.")
                    transcribed_text_val = ""
                st.session_state.transcribed_text = transcribed_text_val
            
        # Display inside a styled container (editable text area)
        st.session_state.transcribed_text = st.text_area(
            "Recognized Transcription (Edit if corrections are needed):",
            value=st.session_state.transcribed_text,
            height=120
        )

    # ==========================================================================
    # RIGHT PANEL: Accent Shift & Graph Visualizations
    # ==========================================================================
    with col_right:
        st.header("Accent Conversion Panel")
        
        accent_options = {
            "American 🇺🇸": "american",
            "British 🇬🇧": "british",
            "Indian 🇮🇳": "indian",
            "Japanese 🇯🇵": "japanese"
        }
        
        selected_display = st.selectbox("Choose Target Accent:", list(accent_options.keys()))
        selected_accent_val = accent_options[selected_display]
        
        # Target Emotion dropdown selection
        emotion_options = {
            f"Auto-Detect ({emotion})": emotion,
            "Neutral 😐": "Neutral",
            "Happy/Excited 😊": "Happy/Excited",
            "Sad 😢": "Sad",
            "Angry 😠": "Angry"
        }
        selected_emotion_display = st.selectbox("Choose Target Emotion:", list(emotion_options.keys()))
        selected_emotion_val = emotion_options[selected_emotion_display]
        
        # Action button
        convert_clicked = st.button("Convert Accent ⚡", type="primary", use_container_width=True)
        
        if convert_clicked:
            if not st.session_state.transcribed_text or not st.session_state.transcribed_text.strip():
                st.warning("Transcription is empty. Please supply a transcription string.")
            else:
                with st.spinner("Synthesizing accent shifting output..."):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_filename = f"{selected_accent_val}_{timestamp}.mp3"
                    results_dir = os.path.join(ROOT_DIR, "results")
                    os.makedirs(results_dir, exist_ok=True)
                    output_path = os.path.join(results_dir, output_filename)
                    
                    # Clear any previous error log
                    error_log_path = os.path.join(ROOT_DIR, "results", "error_log.txt")
                    if os.path.exists(error_log_path):
                        try:
                            os.remove(error_log_path)
                        except Exception:
                            pass
                            
                    # Run Conversion (with selected emotion rate adjustment)
                    success = convert_text_to_speech(
                        st.session_state.transcribed_text,
                        selected_accent_val,
                        output_path,
                        emotion=selected_emotion_val
                    )
                    
                    if success:
                        st.session_state.converted_audio_path = output_path
                        st.session_state.converted_audio_name = output_filename
                        st.session_state.converted_accent_display = selected_display
                        st.balloons()
                    else:
                        err_detail = ""
                        if os.path.exists(error_log_path):
                            try:
                                with open(error_log_path, "r", encoding="utf-8") as f_err:
                                    err_detail = f_err.read()
                            except Exception:
                                pass
                        st.error("Conversion failed. Check edge-tts connections.")
                        if err_detail:
                            st.write("**Technical Details:**")
                            st.code(err_detail)

        # Display Converted Voice if it exists in session state (prevents clear on rerun)
        if st.session_state.converted_audio_path is not None:
            st.success("Conversion Completed Successfully!")
            
            # Before vs After Side-by-Side Comparison
            st.write("### Before vs After Comparison")
            comp_col1, comp_col2 = st.columns(2)
            with comp_col1:
                st.write("🎙️ **Original Voice**")
                st.audio(temp_filepath, format=audio_mime)
            with comp_col2:
                st.write(f"🔊 **{st.session_state.converted_accent_display} Voice**")
                st.audio(st.session_state.converted_audio_path, format="audio/mp3")
            
            # Download Button (Fix 3)
            with open(st.session_state.converted_audio_path, "rb") as f:
                st.download_button(
                    label="📥 Download Converted Audio",
                    data=f,
                    file_name=st.session_state.converted_audio_name,
                    mime="audio/mpeg",
                    use_container_width=True
                )
                
            # Results summary metrics
            st.divider()
            st.info(f"""
            **Conversion Metadata:**
            * **Detected Emotion:** {emotion}
            * **Target Accent:** {st.session_state.converted_accent_display}
            * **Generated File Name:** `{st.session_state.converted_audio_name}`
            """)

        # Waveform Graph
        st.subheader("Waveform Graph")
        downsample_factor = max(1, len(y) // 1200)
        time_axis = np.arange(0, len(y), downsample_factor) / sr_rate
        y_downsampled = y[::downsample_factor]
        
        fig_wave = go.Figure()
        fig_wave.add_trace(go.Scatter(
            x=time_axis, y=y_downsampled,
            mode='lines', line=dict(color='#3b82f6', width=1.5),
            name="Waveform"
        ))
        fig_wave.update_layout(
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude",
            template="plotly_dark",
            margin=dict(l=20, r=20, t=10, b=10),
            height=220
        )
        st.plotly_chart(fig_wave, use_container_width=True)

    # ==========================================================================
    # EMOTION PRESERVATION ANALYSIS SECTION (Full-Width, visible for all uploads)
    # ==========================================================================
    st.divider()
    st.header("Emotion Preservation Analysis 📊")
    
    st.subheader("Original Audio Contours")
    ep_col1, ep_col2 = st.columns(2)
    with ep_col1:
        st.markdown("📈 **Original Pitch Curve (F0)**")
        times_pitch = librosa.times_like(f0, sr=sr_rate)
        fig_pitch = go.Figure()
        fig_pitch.add_trace(go.Scatter(
            x=times_pitch, y=f0,
            mode='markers+lines', line=dict(color='#ec4899', width=2),
            marker=dict(size=4),
            connectgaps=False,
            name="Original Pitch"
        ))
        fig_pitch.update_layout(
            xaxis_title="Time (seconds)",
            yaxis_title="Frequency (Hz)",
            template="plotly_dark",
            margin=dict(l=20, r=20, t=10, b=10),
            height=250
        )
        st.plotly_chart(fig_pitch, use_container_width=True)
        
    with ep_col2:
        st.markdown("⚡ **Original Energy Curve (RMS)**")
        times_rms = librosa.times_like(rms, sr=sr_rate)
        fig_energy = go.Figure()
        fig_energy.add_trace(go.Scatter(
            x=times_rms, y=rms,
            mode='lines', line=dict(color='#10b981', width=2),
            name="Original Energy"
        ))
        fig_energy.update_layout(
            xaxis_title="Time (seconds)",
            yaxis_title="Energy (RMS)",
            template="plotly_dark",
            margin=dict(l=20, r=20, t=10, b=10),
            height=250
        )
        st.plotly_chart(fig_energy, use_container_width=True)

    # Post-Conversion comparison
    if st.session_state.converted_audio_path is not None:
        # Check caching of converted audio features
        if st.session_state.converted_audio_path_analyzed != st.session_state.converted_audio_path:
            with st.spinner("Running post-conversion contour analysis..."):
                try:
                    y_conv, sr_conv = librosa.load(st.session_state.converted_audio_path, sr=None)
                    f0_conv, voiced_flag, voiced_probs = librosa.pyin(
                        y_conv,
                        fmin=50,
                        fmax=300,
                        sr=sr_conv
                    )
                    rms_conv = librosa.feature.rms(y=y_conv)[0]
                    st.session_state.converted_f0 = f0_conv
                    st.session_state.converted_rms = rms_conv
                    st.session_state.converted_audio_path_analyzed = st.session_state.converted_audio_path
                    st.session_state.converted_sr = sr_conv
                except Exception as e:
                    st.error(f"Failed to analyze converted audio: {e}")
                    
        if st.session_state.converted_f0 is not None and st.session_state.converted_rms is not None:
            metrics = calculate_metrics(
                f0, rms, 
                st.session_state.converted_f0, 
                st.session_state.converted_rms
            )
            
            score = metrics['score']
            if score > 85:
                rating = "Excellent 🟢"
                rating_desc = "Excellent preservation! The prosody and voice intensity curves are highly aligned, preserving original emotional expressiveness."
            elif score > 70:
                rating = "Good 🟡"
                rating_desc = "Good preservation. Standard speaking curves show strong similarities, matching emotional contours."
            elif score > 50:
                rating = "Moderate 🟠"
                rating_desc = "Moderate preservation. Speech characteristics exhibit emotional variation but differ in overall pacing."
            else:
                rating = "Poor 🔴"
                rating_desc = "Poor preservation. The prosody and energy curves show low similarity, indicating emotional contour mismatch."
                
            st.divider()
            st.subheader("Contour Preservation Assessment")
            
            # Display metrics in cards
            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            p_col1.metric("Emotion Preservation Quality", rating, f"{score:.1f}% Similarity")
            p_col2.metric("Pitch Correlation Score", f"{metrics['pitch_corr']:.2f}")
            p_col3.metric("Energy Correlation Score", f"{metrics['energy_corr']:.2f}")
            p_col4.metric("Preservation Score", f"{score:.1f}%")
            
            st.info(f"💡 **Assessment Detail:** {rating_desc}")
            
            # Detail table
            st.markdown("### Contour Metrics Table")
            st.markdown(f"""
| Acoustic Metric | Original Audio | Converted Audio | Absolute Difference |
| :--- | :---: | :---: | :---: |
| **Mean Pitch** | {metrics['mean_pitch_orig']:.2f} Hz | {metrics['mean_pitch_conv']:.2f} Hz | {metrics['mean_pitch_diff']:.2f} Hz |
| **Mean Energy (RMS)** | {metrics['mean_energy_orig']:.4f} | {metrics['mean_energy_conv']:.4f} | {metrics['mean_energy_diff']:.4f} |
""")
            
            # Comparison plots
            st.markdown("### Converted Audio Contours & Comparison Graphs")
            c_tabs = st.tabs(["Pitch Contour Analysis", "Energy Contour Analysis"])
            
            sr_conv_val = st.session_state.get('converted_sr', 22050)
            times_conv_p = librosa.times_like(st.session_state.converted_f0, sr=sr_conv_val)
            times_conv_e = librosa.times_like(st.session_state.converted_rms, sr=sr_conv_val)
            
            # 1. Pitch Curve comparison
            with c_tabs[0]:
                col_p1, col_p2 = st.columns(2)
                with col_p1:
                    st.write("📉 **Converted Pitch Curve (F0)**")
                    fig_conv_p = go.Figure()
                    fig_conv_p.add_trace(go.Scatter(
                        x=times_conv_p, y=st.session_state.converted_f0,
                        mode='markers+lines', line=dict(color='#3b82f6', width=2),
                        marker=dict(size=4),
                        connectgaps=False,
                        name="Converted Pitch"
                    ))
                    fig_conv_p.update_layout(
                        xaxis_title="Time (seconds)",
                        yaxis_title="Frequency (Hz)",
                        template="plotly_dark",
                        margin=dict(l=20, r=20, t=10, b=10),
                        height=250
                    )
                    st.plotly_chart(fig_conv_p, use_container_width=True)
                    
                with col_p2:
                    st.write("📊 **Original vs. Converted Pitch**")
                    fig_comp_pitch = go.Figure()
                    fig_comp_pitch.add_trace(go.Scatter(
                        x=times_pitch, y=f0,
                        mode='lines', line=dict(color='#ec4899', width=2),
                        name="Original Pitch (F0)"
                    ))
                    fig_comp_pitch.add_trace(go.Scatter(
                        x=times_pitch, y=metrics['f0_conv_aligned'],
                        mode='lines', line=dict(color='#3b82f6', width=2, dash='dash'),
                        name="Converted Pitch (Aligned)"
                    ))
                    fig_comp_pitch.update_layout(
                        xaxis_title="Time (seconds)",
                        yaxis_title="Frequency (Hz)",
                        template="plotly_dark",
                        margin=dict(l=20, r=20, t=10, b=10),
                        height=250
                    )
                    st.plotly_chart(fig_comp_pitch, use_container_width=True)
                    
            # 2. Energy Curve comparison
            with c_tabs[1]:
                col_e1, col_e2 = st.columns(2)
                with col_e1:
                    st.write("⚡ **Converted Energy Curve (RMS)**")
                    fig_conv_e = go.Figure()
                    fig_conv_e.add_trace(go.Scatter(
                        x=times_conv_e, y=st.session_state.converted_rms,
                        mode='lines', line=dict(color='#a855f7', width=2),
                        name="Converted Energy"
                    ))
                    fig_conv_e.update_layout(
                        xaxis_title="Time (seconds)",
                        yaxis_title="Energy (RMS)",
                        template="plotly_dark",
                        margin=dict(l=20, r=20, t=10, b=10),
                        height=250
                    )
                    st.plotly_chart(fig_conv_e, use_container_width=True)
                    
                with col_e2:
                    st.write("📊 **Original vs. Converted Energy**")
                    fig_comp_energy = go.Figure()
                    fig_comp_energy.add_trace(go.Scatter(
                        x=times_rms, y=rms,
                        mode='lines', line=dict(color='#10b981', width=2),
                        name="Original Energy (RMS)"
                    ))
                    fig_comp_energy.add_trace(go.Scatter(
                        x=times_rms, y=metrics['rms_conv_aligned'],
                        mode='lines', line=dict(color='#a855f7', width=2, dash='dash'),
                        name="Converted Energy (Aligned)"
                    ))
                    fig_comp_energy.update_layout(
                        xaxis_title="Time (seconds)",
                        yaxis_title="Energy (RMS)",
                        template="plotly_dark",
                        margin=dict(l=20, r=20, t=10, b=10),
                        height=250
                    )
                    st.plotly_chart(fig_comp_energy, use_container_width=True)
    else:
        st.info("⚡ Convert the accent of the audio to view converted contours, comparison graphs, and similarity scores.")

else:
    st.info("👈 Please upload a WAV or MP3 audio file to begin the pipeline.")
    st.divider()
    st.subheader("DP6 Accent Shift Architecture Overview")
    st.markdown("""
    This project runs dynamic acoustic feature processing:
    1. **Feature Extraction:** Standard libraries extract pitch ($F_0$) contours via pYIN and frame-level Root Mean Square (RMS) energy.
    2. **Emotion Classification:** Baseline rules identify speech sentiment (Angry, Happy, Sad, Neutral) using physical vocal parameters.
    3. **ASR (STT):** Translates speech content into text, isolating voice structure from raw syntax.
    4. **Neural Speech Synthesis:** Microsoft Edge neural voices shift the accent structure while retaining context.
    """)

# Footer (Fix 5)
st.divider()
st.caption("DP6 – Accent Shift | Speech Processing, Emotion Analysis and Accent Conversion")
