"""
Audio Clip Detection via FFT-based Similarity Matching
-------------------------------------------------------
Given a full audio recording and a short clip taken from within it,
this script locates the clip's position in the recording by sliding
a window across the signal and comparing frequency-domain (FFT)
representations using cosine similarity.

Pipeline:
    1. Load the full audio signal (mono, converted from stereo if needed)
    2. Extract a known clip from a chosen start time
    3. Compute the clip's FFT magnitude spectrum
    4. Slide a window across the full signal, computing FFT similarity
       at each step
    5. Report the best-matching position and visualize the results
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile


def load_audio(filename):
    """Load a WAV file and convert to mono float32."""
    sampling_freq, signal = wavfile.read(filename)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float32)
    return sampling_freq, signal


def plot_time_domain(signal, sampling_freq):
    """Plot the full signal in the time domain."""
    time_axis = np.arange(len(signal)) / sampling_freq
    plt.figure(figsize=(12, 4))
    plt.plot(time_axis, signal, linewidth=0.6)
    plt.title("Full Signal (Time Domain)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()


def extract_clip(signal, sampling_freq, start_sec, duration_sec):
    """Extract a clip of given duration starting at start_sec."""
    start_sample = int(start_sec * sampling_freq)
    clip_length = int(duration_sec * sampling_freq)
    end_sample = start_sample + clip_length
    clip = signal[start_sample:end_sample]
    return clip, start_sample


def compute_fft(segment):
    """Return the one-sided FFT magnitude spectrum of a segment."""
    n = len(segment)
    fft_full = np.fft.fft(segment)
    fft_onesided = np.abs(fft_full[:n // 2])
    return fft_onesided


def plot_frequency_domain(fft_magnitude, sampling_freq, segment_length):
    """Plot a one-sided FFT magnitude spectrum."""
    freq_axis = np.fft.fftfreq(segment_length, d=1.0 / sampling_freq)
    freq_axis = freq_axis[:segment_length // 2]
    plt.figure(figsize=(12, 4))
    plt.plot(freq_axis, fft_magnitude, linewidth=0.7)
    plt.title("Clip (Frequency Domain)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.tight_layout()
    plt.show()


def sliding_window_match(signal, clip_fft, clip_length, step_size="default"):
    """
    Slide a window of clip_length across signal, computing cosine
    similarity between each window's FFT and the clip's FFT.
    """
    if step_size == "default":
        step_size = max(1, clip_length // 10)

    num_samples = len(signal)
    positions = range(0, num_samples - clip_length + 1, step_size)
    scores = []
    clip_norm = np.linalg.norm(clip_fft)

    for start in positions:
        window = signal[start: start + clip_length]
        window_fft = compute_fft(window)
        window_norm = np.linalg.norm(window_fft)

        if clip_norm == 0 or window_norm == 0:
            score = 0.0
        else:
            score = np.dot(clip_fft, window_fft) / (clip_norm * window_norm)

        scores.append(score)

    return np.array(scores), list(positions)


def detect_best_match(scores, positions, sampling_freq):
    """Return the sample index, time, and score of the best match."""
    best_index = np.argmax(scores)
    best_sample = positions[best_index]
    best_time = best_sample / sampling_freq
    best_score = scores[best_index]
    return best_sample, best_time, best_score


def plot_similarity_scores(scores, positions, sampling_freq,
                            actual_start, detected_start):
    """Plot similarity score vs time, marking actual and detected positions."""
    time_axis = np.array(positions) / sampling_freq
    actual_time = actual_start / sampling_freq
    detected_time = detected_start / sampling_freq

    plt.figure(figsize=(12, 4))
    plt.plot(time_axis, scores, color="mediumseagreen",
             linewidth=0.7, label="Similarity Score")
    plt.axvline(actual_time, color="blue", linestyle="--", linewidth=1.5,
                label=f"Actual position ({actual_time:.3f} s)")
    plt.axvline(detected_time, color="red", linestyle=":", linewidth=1.5,
                label=f"Detected position ({detected_time:.3f} s)")
    plt.title("Similarity Score vs. Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Normalised Similarity")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_clip_vs_detected(clip, detected_segment, sampling_freq):
    """Plot the original clip and the detected segment side by side."""
    time_axis = np.arange(len(clip)) / sampling_freq

    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, clip, color="blue", linewidth=0.7)
    plt.title("Original Clip (Time Domain)")
    plt.ylabel("Amplitude")

    plt.subplot(2, 1, 2)
    plt.plot(time_axis, detected_segment, color="red", linewidth=0.7)
    plt.title("Detected Segment (Time Domain)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")

    plt.suptitle("Clip vs. Detected Segment", fontweight="bold")
    plt.tight_layout()
    plt.show()


def main():
    # --- Configuration ---
    audio_path = "Audio.wav"
    clip_start_sec = 5.0
    clip_duration_sec = 3.0
    step_size = "default"

    # --- Load audio ---
    sampling_freq, signal = load_audio(audio_path)
    clip_length_samples = int(clip_duration_sec * sampling_freq)

    print(f"Sampling Frequency : {sampling_freq} Hz")
    print(f"Full Signal Length : {len(signal)} samples "
          f"({len(signal) / sampling_freq} s)")
    print(f"Clip Length        : {clip_length_samples} samples "
          f"({clip_duration_sec} s)")

    plot_time_domain(signal, sampling_freq)

    # --- Extract and visualize the reference clip ---
    clip, actual_start = extract_clip(signal, sampling_freq,
                                       clip_start_sec, clip_duration_sec)
    clip_time = np.arange(len(clip)) / sampling_freq

    plt.figure(figsize=(12, 4))
    plt.plot(clip_time, clip, linewidth=0.7)
    plt.title("Clip (Time Domain)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()

    print(f"Original Clip Position : sample {actual_start} ({clip_start_sec} s)")

    # --- Frequency domain analysis ---
    clip_fft = compute_fft(clip)
    plot_frequency_domain(clip_fft, sampling_freq, len(clip))

    # --- Sliding window search ---
    scores, positions = sliding_window_match(signal, clip_fft,
                                              len(clip), step_size)
    detected_sample, detected_time, best_score = detect_best_match(
        scores, positions, sampling_freq)

    print(f"Detected Position   : sample {detected_sample} ({detected_time} s)")
    print(f"Best Similarity Score : {best_score}")

    plot_similarity_scores(scores, positions, sampling_freq,
                            actual_start, detected_sample)

    detected_segment = signal[detected_sample: detected_sample + len(clip)]
    plot_clip_vs_detected(clip, detected_segment, sampling_freq)


if __name__ == "__main__":
    main()
