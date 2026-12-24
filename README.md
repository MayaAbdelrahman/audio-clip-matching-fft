# Audio Clip Detection via FFT Similarity Matching

A signal processing project that locates a short audio clip's position within
a longer recording by comparing frequency-domain (FFT) representations across
a sliding window, using cosine similarity as the matching metric.

Built for our **Signals and Systems** course.

## Overview

Given a full-length `.wav` recording and a short excerpt taken from somewhere
inside it, this script:

1. Loads and preprocesses the audio (stereo → mono)
2. Extracts a known reference clip
3. Computes the clip's FFT magnitude spectrum
4. Slides a window of matching length across the full signal
5. Scores each window against the clip via cosine similarity in the frequency domain
6. Reports and visualizes the detected position vs. the true position

## Example Result

On a 284-second test recording (44.1 kHz), searching for a 3-second clip
originally located at **5.0 s**:

| Metric | Value |
|---|---|
| Detected position | 5.1 s |
| Similarity score | 0.993 |

The small offset comes from the step size used in the sliding window search
(a speed/precision trade-off — see below).

## Visual Output

The script generates the following plots:

**Full signal (time domain)**
![Full signal](images/01_full_signal.jpeg)

**Extracted clip (time domain)**
![Clip time domain](images/02_clip_time_domain.jpeg)

**Clip spectrum (frequency domain)**
![Clip frequency domain](images/03_clip_frequency_domain.jpeg)

**Similarity score vs. time**, with actual vs. detected position marked
![Similarity score](images/04_similarity_score.jpeg)

**Original clip vs. detected segment**
![Clip vs detected](images/05_clip_vs_detected.jpeg)

## How It Works

- **FFT magnitude spectra** are used instead of raw waveforms so the match is
  robust to small time-domain phase shifts / misalignments.
- **Cosine similarity** between spectra gives a normalized score between
  0 and 1, independent of signal amplitude.
- **Sliding window step size** defaults to `clip_length // 10`, trading
  detection precision for speed. Set `step_size` to `1` for sample-accurate
  detection at higher computational cost.

## Requirements

```
numpy
scipy
matplotlib
```

Install with:

```bash
pip install -r requirements.txt
```

## Usage

Place any `.wav` recording in the project directory (default expected name:
`Audio.wav`; audio files aren't included in the repository), then run:

```bash
python signal_matcher.py
```

Edit the configuration block at the top of `main()` to change the input file,
clip start time, clip duration, or step size.

## Possible Extensions

- Normalized cross-correlation as an alternative/complementary metric
- Spectrogram-based (STFT) matching for time-varying signals
- Batch matching of multiple clips against one recording
- Noise robustness testing (matching under added noise / different SNRs)

## Project Structure

```
signal_matcher.py   the full pipeline: loading, FFT, sliding-window search, plots
requirements.txt    Python dependencies
images/             the plots shown above
```

## Team

- Maya Abdelrahman
- Sarah Hany
- Karim Sherif
