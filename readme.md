# AI Music Archaeologist

An exploration of whether AI can uncover the hidden structure and characteristics of music from raw audio signals.

## Overview

The **AI Music Archaeologist** is designed to decompose, represent, compare, and understand music at different levels — from low-level audio signals to higher-level musical structure. Instead of treating a song simply as an audio file, the project extracts meaningful information about:

- **Amplitude** - Loudness and energy of audio
- **Frequency** - Spectral centroid, bandwidth, rolloff, and chroma vectors
- **Timbre** - Quality and tone color via MFCCs
- **Pitch** - Fundamental frequency tracking with pYIN
- **Rhythm** - Onset detection and temporal patterns

## Project Statement

The goal is not to build a music recommendation system or a generic AI application. The goal is to understand **what information is actually present in audio, how machines can extract it, and how those representations can be used to reason about music.**

The project progressively explores questions such as:

> **Can a machine discover the structure of a piece of music from its audio signal?**

and eventually:

> **Can it compare two pieces of music and explain what makes them similar or different?**

## Learning Journey

Key insights gathered during development:

- **STFT vs CQT**: Understanding how different transforms handle musical pitch spacing
- **Chroma and Pitch Class**: Grouping notes across octaves to compare melodies regardless of register
- **Harmonics**: Identifying overtones that give instruments their unique tone color
- **RMS Energy**: Using effective power measurements that match human hearing perception
- **Spectral Features**: Measuring brightness, density, and high-frequency content
- **MFCCs**: Capturing sound texture and "color" aligned with human hearing

## Technical Stack

- **Librosa**: Audio feature extraction and analysis
- **Python**: Core implementation language
- **ML/GenAI techniques**: For reasoning about musical relationships

## Roadmap

### Current Phase: Audio Representations

1. Visualize audio: waveform, spectrogram, pitch, onset/chroma information
2. Learn basic music concepts: rhythm, melody, harmony, timbre, tempo
3. Convert features into JSON profiles for LLM consumption
4. Build intuition around what representations enable music comparison

### Future Directions

- Compare two pieces of music and explain similarities/differences
- Identify different dimensions of similarity (rhythm, melody, harmony)
- Explain *why* two pieces are considered similar
- Explore Indian vs Western music classification
- Music generation using models like ACE-Step-1.5

## Guiding Principle

**Start small, learn from results, and progressively increase complexity.** The project is an investigation into what AI can discover about music structure, not a predetermined implementation plan.

The bigger question: *Can I build a system that listens to music and discovers something meaningful about its structure or relationships that isn't obvious from looking at the raw audio?*

## Getting Started

```bash
# Activate project environment
source scripts/activate_project.sh

# Explore a piano sample
python src/audio_load.py --sample piano_key_sample.wav
```

## Structure

```
audio_recordings/   # Sample audio files
docs/               # Documentation and learnings
scripts/            # Project scripts
src/
  audio_load.py     # Audio loading utilities
  datamodels/       # Feature vector models
  sound_features/   # Sound feature extraction
```

---

*This project is an ongoing investigation into AI-driven music analysis.*