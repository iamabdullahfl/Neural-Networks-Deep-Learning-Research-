import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

path = r'D:\5th Semester\Artificial Neural Networks and Deep Learning\Labs\speech_commands\forward\0a2b400e_nohash_1.wav'

audio, sr = librosa.load(path, sr=16000)
print("Sample Rate = ", sr)

########################################################################
# Waveform
plt.figure(figsize=(10, 4))
librosa.display.waveshow(audio, sr=sr)
plt.title('Waveform of Audio')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.tight_layout()
plt.show()

########################################################################
# Mel-spectrogram
spectrogram = librosa.feature.melspectrogram(y=audio, sr=sr)
mel_spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

plt.figure(figsize=(10, 4))
librosa.display.specshow(mel_spectrogram_db, sr=sr, x_axis='time', y_axis='mel')
plt.colorbar(format='%+2.0f dB')
plt.title('Mel-spectrogram')
plt.tight_layout()
plt.show()

########################################################################
# Chromagram
chromagram = librosa.feature.chroma_stft(y=audio, sr=sr)

plt.figure(figsize=(10, 4))
librosa.display.specshow(chromagram, sr=sr, x_axis='time', y_axis='chroma')
plt.colorbar(label='Relative intensity')
plt.title('Chromagram')
plt.tight_layout()
plt.show()