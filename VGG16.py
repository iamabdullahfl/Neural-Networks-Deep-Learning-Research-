# import os
# import numpy as np
# import pandas as pd
# from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Rescaling, Dropout
# from keras.regularizers import l2
# from keras.models import Sequential
# from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
# import tensorflow as tf
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt
# tf.keras.utils.set_random_seed(42)
#
# csv_path = r'/kaggle/input/datasets/abdullah3243/ann-dl-dataset/224x224_rgb.csv'
# X_cache, y_cache = '/kaggle/working/X.npy', '/kaggle/working/y.npy'
#
# if os.path.exists(X_cache):
#     X = np.load(X_cache)
#     y = np.load(y_cache)
# else:
#     xs, ys = [], []
#     with open(csv_path, 'r') as f:
#         first = f.readline()
#         if first.split(',')[0].strip().isdigit():  # no header, first line is data
#             row = np.fromstring(first, dtype=np.uint8, sep=',')
#             ys.append(row[0])
#             xs.append(row[1:])
#         for i, line in enumerate(f):
#             row = np.fromstring(line, dtype=np.uint8, sep=',')
#             if row.size == 0:
#                 continue
#             ys.append(row[0])
#             xs.append(row[1:])
#             if i % 500 == 0:
#                 print(i, flush=True)
#     X = np.stack(xs).reshape(-1, 224, 224, 3)
#     y = np.array(ys, dtype=np.uint8)
#     del xs, ys
#     np.save(X_cache, X)
#     np.save(y_cache, y)
#
# Xtrain, Xtest, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# del X
#
# model = Sequential()
# model.add(Rescaling(1./255, input_shape=(224, 224, 3)))
# model.add(Conv2D(64, (2, 2), activation='relu', padding='same'))
# model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
# model.add(Conv2D(128, (2, 2), activation='relu', padding='same'))
# model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
# model.add(Conv2D(256, (3, 3), activation='relu', padding='same'))
# model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
# model.add(Conv2D(512, (3, 3), activation='relu', padding='same'))
# model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
# model.add(Conv2D(512, (3, 3), activation='relu', padding='same'))
# model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
# model.add(Dropout(0.25))
# model.add(Flatten())
# model.add(Dense(4096, activation='relu', kernel_regularizer=l2(1e-4)))
# model.add(Dropout(0.5))
# model.add(Dense(4096, activation='relu', kernel_regularizer=l2(1e-4)))
# model.add(Dropout(0.5))
# model.add(Dense(3, activation='softmax'))
#
# model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
# model.summary()
#
# early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
# reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1)
# checkpoint = ModelCheckpoint('/kaggle/working/best_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
#
# history = model.fit(Xtrain, y_train, batch_size=32, epochs=100, validation_data=(Xtest, y_test), callbacks=[early_stop, reduce_lr, checkpoint], verbose=1)
#
# result = model.evaluate(Xtest, y_test)
# print("loss=", result[0])
# print("accuracy=", result[1])
# pd.DataFrame(history.history).plot(figsize=(8, 6))
# plt.grid(True)
# plt.show()
#
# model.save('/kaggle/working/final_model.keras')
#
import cv2
import numpy as np
import tensorflow as tf
import pandas as pd

model = tf.keras.models.load_model('VGG_16.keras')
image_paths = ['diffusion_synthetic.png','faceswap.png','test image for gan']

for path in image_paths:
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    x = img.astype('float32')[None, ...]

    probs = model.predict(x)
    print(probs, probs.argmax(axis=1))
