from keras.datasets import mnist
from keras.models import Sequential
from keras.utils import to_categorical
from keras.layers import Dense,Dropout,Activation,BatchNormalization
import matplotlib.pyplot as plt

(trainX, trainY), (testX, testY) = mnist.load_data()
print(trainX.shape)
print(trainY.shape)
print(testX.shape)
print(testY.shape)
trainX = trainX.reshape(60000, 784)
trainX= trainX.astype('float32')/255.0
testX = testX.reshape(10000, 784).astype('float32')/255.0
trainY = to_categorical(trainY)
testY = to_categorical(testY)

model = Sequential()
model.add(Dense(256, input_dim=784,activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.2))
model.add(Dense(128, activation='relu'))
model.add(BatchNormalization())
model.add(Dense(10, activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
summary=model.fit(trainX, trainY, validation_data=(testX, testY), epochs=10, batch_size=128,verbose=1)
performance = model.evaluate(testX, testY)
print(performance)
print(model.summary())

import matplotlib.pyplot  as plt
plt.plot(summary.history['loss'],label='train_loss')
# plt.plot(summary.history['accuracy'],label='train_accuracy')
plt.plot(summary.history['val_loss'],label='val/testing_loss')
# plt.plot(summary.history['val_accuracy'],label='val/testing_accuracy')
plt.legend()
plt.show()



p=model.get_weights()
# print("Weight/Variables",p)
for layer in model.layers:
    print("layer=",layer.name)
    if len(layer.get_weights())>0:
        if layer.name not in ['batch_normalization',"batch_normalization_1"]:
            weights,biases=layer.get_weights()
            print("weights=",weights)
            print("biases=",biases)


