import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras import datasets, losses, Model
from tensorflow.keras.layers import Input, Dense, Flatten, Reshape
from random import randint
from sklearn.model_selection import train_test_split

import pandas as pd
from sklearn.model_selection import train_test_split
dataset = pd.read_csv('Images110.csv')
x = dataset.iloc[:, 1:].values.astype('float32').reshape(-1, 110, 110, 3)
y = dataset.iloc[:, 0].values
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


# Designing Encoder
input_layer = Input(shape=(x_train.shape[1:]))
flatten = Flatten()(input_layer)
hidden = Dense(100, activation='relu')(flatten)
latent = Dense(20, activation='softmax')(hidden)
encoder = Model(inputs=input_layer, outputs=latent, name='encoder')
print(encoder.summary())

######################################################################
input_layer_decoder = Input(shape=encoder.output.shape[1:])
upsampled = Dense(100, activation='relu')(input_layer_decoder)
upsampled1 = Dense(110*110*3, activation='relu')(upsampled)
constructed = Reshape((110, 110, 3))(upsampled1)
decoder = Model(inputs=input_layer_decoder, outputs=constructed, name='decoder')
print (decoder.summary())

autoencoder = Model(inputs=encoder.input, outputs=decoder(encoder.output), name='autoencoder')
print(autoencoder.summary())
autoencoder.compile(optimizer='adam', loss=losses.MeanSquaredError())
summary=autoencoder.fit(x_train, x_train, epochs=100, batch_size=128, validation_data=(x_test, x_test))
plt.plot(summary.history['loss'],label='loss')
plt.plot(summary.history['val_loss'],label='val_loss')
plt.legend(['loss', 'val_loss'])
plt.show()




fig,ax = plt.subplots(5,2,figsize=(10,5))
for i in range(5):
    sample = x_test[randint(0,len(x_test)-1)]
    ax[i,0].imshow(sample)
    ax[i,1].imshow(autoencoder(np.expand_dims(sample,axis=0))[0])

plt.show()

autoencoder.save('autoencoder1.keras')