from tensorflow.keras.datasets import mnist
from matplotlib import pyplot as plt
from keras.utils import to_categorical
from keras.models import Sequential
import pandas as pd
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

##########################################################################

(x_train, y_train), (x_test, y_test) = mnist.load_data()
print(x_train.shape) #(60000,28,28)
print(y_train.shape) #(10000,28,28)
Ytrain=to_categorical(y_train,10)
Ytest=to_categorical(y_test,10)
Xtrain=x_train.reshape((60000,28,28,1))
Xtest=x_test.reshape((10000,28,28,1))

Xtrain=Xtrain.astype('float32')/255
Xtest=Xtest.astype('float32')/255

cnn=Sequential()
cnn.add(Conv2D(filters=38, kernel_size=(5, 5), activation='relu', input_shape=(28,28,1)))
cnn.add(MaxPooling2D(pool_size=(2, 2)))
cnn.add(Conv2D(filters=64, kernel_size=(5, 5), activation='relu',padding='valid',strides=(2,2)))
cnn.add(MaxPooling2D(pool_size=(2, 2)))
cnn.add(Flatten())
cnn.add(Dense(units=10, activation='softmax'))

cnn.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
result=cnn.fit(Xtrain,Ytrain,epochs=2,batch_size=128,verbose=1)
print(cnn.summary())
loss,accuracy=cnn.evaluate(Xtest,Ytest)
print('loss:',loss,'accuracy:',accuracy)
pd.DataFrame(result.history).plot()
plt.show()
cnn.save('cnn_mnist.keras')
from PIL import Image
import cv2
import tensorflow as tf
import numpy as np
model =tf.keras.models.load_model('cnn_mnist.keras')
image=cv2.imread('mnist_image.png',cv2.IMREAD_GRAYSCALE)
image1=cv2.resize(image,(28,28))
test_image=np.expand_dims(image1,axis=0)
test_image=test_image.reshape(1,28,28,1)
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




