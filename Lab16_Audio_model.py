import librosa
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import glob
import random
################################################
train_set,test_set=tf.keras.utils.audio_dataset_from_directory(
    directory='./Audios',
    batch_size=16,
    validation_split=0.2,
    output_sequence_length=16000,
    seed=0,
    subset='both')
#############################################3
label_names=np.array(train_set.class_names)
print("Labels=",label_names)
##############################################
def sequeeze(audio,labels):
    audio=tf.squeeze(audio,axis=-1)
    return audio, labels
##################################
train_set=train_set.map(sequeeze,tf.data.AUTOTUNE)
test_set=test_set.map(sequeeze,tf.data.AUTOTUNE)
##########################################################
def get_spectrogram(waveform):
    spectrogram = tf.signal.stft(waveform, frame_length=255, frame_step=128)
    spectrogram = tf.abs(spectrogram)
    return spectrogram[..., tf.newaxis]
def get_spectrogram_dataset(dataset):
    dataset = dataset.map(lambda x, y: (get_spectrogram(x), y),num_parallel_calls=tf.data.AUTOTUNE)
    return dataset
##############################################################
# Applying the function on the audio dataset
train_set = get_spectrogram_dataset(train_set)
test_set = get_spectrogram_dataset(test_set)
train_set_shape = train_set.element_spec[0].shape
test_set_shape = test_set.element_spec[0].shape
print("Train set shape:", train_set_shape)
print("Testing set shape:", test_set_shape)
########################################################
def get_model(input_shape, num_labels):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        # Resizing the input to a square image of size 64 x 64 and normalizing it
        tf.keras.layers.Resizing(64, 64),
        tf.keras.layers.Normalization(),
        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.Conv2D(128, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_labels, activation='softmax')
    ])
    model.summary()
    return model
input_shape = next(iter(train_set))[0][0].shape
print("Input shape:", input_shape)
num_labels = len(label_names)
model = get_model(input_shape, num_labels)
model.compile(optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),metrics=['accuracy'])
history = model.fit(train_set,validation_data=test_set,epochs=1)
model.save('audio_model.keras')
metrics = history.history
plt.figure(figsize=(10, 5))
# Plotting training and validation loss
plt.subplot(1, 2, 1)
plt.plot(history.epoch, metrics['loss'], label='loss')
plt.plot(history.epoch, metrics['val_loss'], label='val_loss')
plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Loss')
# Plotting training and validation accuracy
plt.subplot(1, 2, 2)
plt.plot(history.epoch, metrics['accuracy'], label='accuracy')
plt.plot(history.epoch, metrics['val_accuracy'], label='val_accuracy')
plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.show()
####################################
true_label = 'left'
path = random.choice(glob.glob(f'Audios/{true_label}/*.wav'))
print("Testing file:", path)
audio,sr=librosa.load(path,sr=16000)
audio = librosa.util.fix_length(audio, size=16000)
x = get_spectrogram(audio)
x = tf.expand_dims(x, axis=0)
prediction = model(x, training=False).numpy()
print(prediction)
predicted = (
    label_names)[np.argmax(prediction[0])]
plt.bar(label_names, prediction[0])
plt.title(f'Prediction : {predicted} (Actual : {true_label})')
plt.show()
model.save("audio_model.keras")
