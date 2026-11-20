import numpy as np
from keras.layers import Conv2D,MaxPooling2D,Flatten,Dense
from keras.optimizers import Adam
import tensorflow as tf
from keras.utils import to_categorical
from keras.models import Sequential
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.python.keras.layers import AvgPool2D
from tensorflow.python.keras.layers.pooling import Pooling2D
import matplotlib.pyplot as plt

data = pd.read_csv(r'D:\5th Semester\Artificial Neural Networks and Deep Learning\Labs\dataset\Image32.csv')
X = data.iloc[:, 1:].values
y = data.iloc[:, 0].values

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

Xtrain = x_train / 255.0
Xtest = x_test / 255.0

model = Sequential()
model.add(Conv2D(6, (5, 5), activation='relu', padding='same',input_shape=Xtrain.shape[1:]))
model.add(AvgPool2D(pool_size=(2, 2), strides=(2, 2)))
model.add(Conv2D(16, (5, 5), activation='relu', padding='same',input_shape=Xtrain.shape[1:]))
model.add(AvgPool2D(pool_size=(2, 2), strides=(2, 2)))
model.add(Conv2D(120, (5, 5), activation='relu', padding='same',input_shape=Xtrain.shape[1:]))

model.add(Flatten())
model.add(Dense(84, activation='relu', input_shape=Xtrain.shape[1:]))
model.add(Dense(3, activation='softmax'))


model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()


history = model.fit(Xtrain, y_train, batch_size=32, epochs=100, validation_split=0.15, verbose=1)

result = model.evaluate(Xtest, y_test)
print("loss=", result[0])
print("accuracy=", result[1])
pd.DataFrame(history.history).plot(figsize=(8, 6))
plt.grid(True)
plt.show()
model.save('LeNet5.keras')

import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model('LeNet5.keras')

img = cv2.imread('diffusion_synthetic.png')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (32, 32))
x = img.astype('float32')[None, ...]

probs = model.predict(x)
print(probs, probs.argmax(axis=1))