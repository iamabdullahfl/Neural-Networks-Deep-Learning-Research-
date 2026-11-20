from keras.datasets import mnist
from keras.models import Sequential
from keras.utils import to_categorical
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense,Activation
import matplotlib.pyplot as plt
import pandas as pd
#
# (X_train, y_train), (X_test, y_test) = mnist.load_data()
# print(X_train.shape, y_train.shape)
# print(X_test.shape, y_test.shape)
#
# print(y_train)
#
#
# X_train = X_train.reshape(60000,784)
# X_test = X_test.reshape(10000,784)
# y_train = to_categorical(y_train,10)
# testY=to_categorical(y_test,10)
#
# model = Sequential(
#     [
#         Dense(999,input_dim=784),
#         Activation('relu'),
#         Dense(999,input_dim=999),
#         Activation('relu'),
#         Dense(10),
#         Activation('softmax')
#     ]
# )
# model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# summary=model.fit(X_train,y_train,epochs=10,batch_size=128)
# result=model.evaluate(X_test,y_test)
# print ("loss=",result[0])
# print ("accuracy=",result[1])
# pd.DataFrame(summary.history).plot(figsize=(8,6))
# plt.grid(True)
# plt.show()
# model.save('mnist_trained.keras')
#
#
#
#
from keras.datasets import mnist
from keras.models import Sequential
from keras.utils import to_categorical
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense,Activation
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf

model =tf.keras.models.load_model('mnist_trained.keras')
image=cv2.imread('test image for gan.png')
image1=cv2.resize(image,(28,28))
test_image=np.expand_dims(image1,axis=0)
test_image=test_image.reshape(1,784)
p=model.predict(test_image)
print(p)
labels={0:"O digit",
        1:"1 digit",
        2:"2 digit",
        3:"3 digit",
        4:"4 digit",
        5:"5 digit",
        6:"6 digit",
        7:"7 digit",
        8:"8 digit",
        9:"9 digit",
        }
ind=np.argmax(p)
print(labels)

