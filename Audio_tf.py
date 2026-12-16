import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
# ############################################
# 1. Load audio and display waveform
# ############################################
audio, sr = sf.read('Audios/backward/0a2b400e_nohash_0.wav')
# Convert stereo audio to mono
if audio.ndim == 2:
    audio = np.mean(audio, axis=1)
audio = audio.astype(np.float32)
print('Original sample rate =', sr)
duration = len(audio) / sr
time = np.arange(len(audio)) / sr
plt.figure(figsize=(12, 4))
plt.plot(time, audio)
plt.title('Waveform of audio')
plt.ylabel('Amplitude')
plt.xlabel('Time (s)')
plt.tight_layout()
plt.show()
# ############################################
# 2. Resample audio to 16000 Hz
# ############################################
target_sr = 16000
# Proper audio resampling
common = gcd(sr, target_sr)
up = target_sr // common
down = sr // common
audio = resample_poly(audio, up, down).astype(np.float32)
sr = target_sr
# Convert audio into a TensorFlow tensor
audio = tf.convert_to_tensor(audio, dtype=tf.float32)
print('New sample rate =', sr)
# ############################################
# 3. Calculate STFT
# ############################################
frame_length = 2048
frame_step = 512
fft_length = 2048
stft = tf.signal.stft(
    audio,
    frame_length=frame_length,
    frame_step=frame_step,
    fft_length=fft_length
)
magnitude = tf.abs(stft)
power = magnitude ** 2
# Actual frequency values for STFT bins
num_bins = fft_length // 2 + 1
frequencies = tf.linspace(
    0.0,
    sr / 2,
    num_bins
)
# Time values for STFT frames
num_frames = tf.shape(stft)[0]
times = (
    tf.range(num_frames, dtype=tf.float32)
    * frame_step / sr
).numpy()
# ############################################
# 4. Mel spectrogram
# ############################################
mel_filter = tf.signal.linear_to_mel_weight_matrix(
    num_mel_bins=128,
    num_spectrogram_bins=num_bins,
    sample_rate=sr,
    lower_edge_hertz=0,
    upper_edge_hertz=sr / 2
)
mel_spectrogram = tf.matmul(power, mel_filter)
# Convert Mel spectrogram into decibels
mel_max = tf.reduce_max(mel_spectrogram)
mel_spectrogram_db = 10.0 * tf.math.log(
    tf.maximum(mel_spectrogram / tf.maximum(mel_max, 1e-10),1e-10)) / tf.math.log(10.0)
plt.figure(figsize=(12, 4))
plt.imshow(
    mel_spectrogram_db.numpy().T,
    origin='lower',
    aspect='auto',
    extent=[0, len(audio) / sr, 0, 128],
    cmap='magma'
)
plt.colorbar(format='%+2.0f dB')
plt.title('Mel Spectrogram')
plt.xlabel('Time (s)')
plt.ylabel('Mel frequency bins')
plt.tight_layout()
plt.show()
# ############################################
# 5. Chromagram
# ############################################
# Convert tensors into NumPy arrays for pitch mapping
frequency_values = frequencies.numpy()
magnitude_values = magnitude.numpy()
# Ignore zero and very low frequencies
valid = frequency_values >= 20
valid_frequencies = frequency_values[valid]
valid_magnitude = magnitude_values[:, valid]
# Convert frequencies into MIDI note numbers
midi_notes = 69 + 12 * np.log2(valid_frequencies / 440.0)
# Map MIDI notes to 12 pitch classes
chroma_indices = np.round(midi_notes).astype(int) % 12
# Create chromagram: frames x 12 notes
chroma = np.zeros((valid_magnitude.shape[0], 12))
for i in range(12):
    selected = chroma_indices == i
    if np.any(selected):
        chroma[:, i] = np.sum(
            valid_magnitude[:, selected],
            axis=1
        )
# Normalize each frame
chroma = chroma / (np.max(chroma, axis=1, keepdims=True) + 1e-10)
plt.figure(figsize=(12, 4))
plt.imshow(
    chroma.T,
    origin='lower',
    aspect='auto',
    extent=[0, len(audio) / sr, 0, 12],
    cmap='magma'
)
plt.yticks(
    np.arange(12) + 0.5,
    ['C', 'C#', 'D', 'D#', 'E', 'F',
     'F#', 'G', 'G#', 'A', 'A#', 'B']
)
plt.colorbar()
plt.title('STFT Chromagram')
plt.xlabel('Time (s)')
plt.ylabel('Musical notes')
plt.tight_layout()
plt.show()
# ############################################
# 6. Extract 13 MFCCs
# ############################################
# Convert Mel spectrogram into log scale
log_mel = tf.math.log(tf.maximum(mel_spectrogram, 1e-6))
# Calculate MFCCs
mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)
# Keep the first 13 coefficients
mfccs = mfccs[:, :13]
plt.figure(figsize=(10, 4))
plt.imshow(
    mfccs.numpy().T,
    origin='lower',
    aspect='auto',
    extent=[0, len(audio) / sr, 0, 13],
    cmap='magma'
)
plt.colorbar()
plt.title('MFCC')
plt.xlabel('Time (s)')
plt.ylabel('MFCC coefficients')
plt.tight_layout()
plt.show()
# ############################################
# 7. Spectral Centroid
# ############################################
spectral_centroid = tf.reduce_sum(magnitude * frequencies[tf.newaxis, :],axis=1) / (tf.reduce_sum(magnitude, axis=1) + 1e-10)
plt.figure(figsize=(12, 4))
plt.plot(
    times,
    spectral_centroid.numpy(),
    label='Spectral Centroid'
)
plt.title('Spectral Centroid')
plt.xlabel('Time (s)')
plt.ylabel('Frequency (Hz)')
plt.legend()
plt.tight_layout()
plt.show()
# ############################################
# 8. Spectral Rolloff
# ############################################
# Calculate cumulative spectral power
cumulative_energy = tf.cumsum(power, axis=1)
# Calculate total power in each frame
total_energy = tf.reduce_sum(
    power,
    axis=1,
    keepdims=True
)
# Find the 85% energy threshold
threshold = 0.85 * total_energy
# Find the first frequency bin reaching 85%
rolloff_indices = tf.argmax(
    tf.cast(cumulative_energy >= threshold, tf.int32),
    axis=1,
    output_type=tf.int32
)
# Convert frequency-bin indices into Hz
spectral_rolloff = tf.gather(
    frequencies,
    rolloff_indices
)
plt.figure(figsize=(12, 4))
plt.plot(
    times,
    spectral_rolloff.numpy(),
    color='red',
    label='Spectral Rolloff'
)
plt.title('Spectral Rolloff')
plt.xlabel('Time (s)')
plt.ylabel('Frequency (Hz)')
plt.legend()
plt.tight_layout()
plt.show()