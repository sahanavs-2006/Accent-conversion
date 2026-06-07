# DP6 – Accent Shift Hackathon Submission

## Overview

DP6 – Accent Shift is an **emotion‑preserving accent conversion** tool. It:
- Analyses the acoustic properties (pitch, energy) of an input speech file.
- Performs speech‑to‑text transcription using Google Web Speech API.
- Lets the user select a target accent (American, British, Indian, Japanese).
- Synthesises the same transcript in the chosen accent using Microsoft Edge neural TTS, preserving the detected emotion.
- Provides visual comparisons of pitch/energy contours and a quantitative similarity score.

The project includes a modern **Streamlit dashboard** for an interactive web UI, a command‑line pipeline (`src/full_pipeline.py`) and a reusable analysis library.

## Quick Start

```bash
# 1. Clone the repo (already done) and install dependencies
pip install -r requirements.txt

# 2. Run the Streamlit app (local demo)
streamlit run app/streamlit_app.py
```

Upload a WAV/MP3 file, let the system analyse it, edit the transcription if needed, choose an accent, and download the converted audio.

## Hackathon Submission Checklist

- [x] All source code in `src/` and the Streamlit UI in `app/`.
- [x] Clean `.gitignore` (excludes caches, virtual envs, temporary audio, and large generated MP3s).
- [x] No compiled byte‑code (`__pycache__` removed).
- [x] Minimal required data – only `data/sample.wav` is kept as a demo input.
- [x] `README.md` with description, usage, and demo steps.
- [x] `LICENSE` (MIT) included.
- [x] Project pushes to the public repository `https://github.com/sahanavs-2006/Accent-conversion`.

## Development Notes

- The `results/` folder is ignored; only demo MP3s prefixed with `demo_` will be tracked if needed.
- The code is written for Python 3.13.
- The Streamlit UI uses custom styling for a premium look (gradient titles, cards, and interactive plots).

Feel free to explore the code, add new accents, or improve the emotion detection logic.
