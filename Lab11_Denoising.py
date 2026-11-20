import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras import datasets, losses, Model
from tensorflow.keras.layers import Input, Dense, Flatten, Reshape
from random import randint
from sklearn.model_selection import train_test_split

dataset = pd.read_csv('Dataset/images110.csv', header=None)
x = dataset.drop(0, axis=1).values.astype('uint8').reshape(-1, 110, 110, 3)[..., ::-1]
x_train, x_test = train_test_split(x, test_size=0.2, random_state=42)
x_train=x_train.astype('float32')/255.0
x_test=x_test.astype('float32')/255.0
noise_factor=0.4
x_train_noisy=(x_train+noise_factor*np.random.normal(loc=0.0,scale=1.0,size=x_train.shape))
x_train_noisy=np.clip(x_train_noisy,0.,1.)
x_test_noisy=(x_test+noise_factor*np.random.normal(loc=0.0,scale=1.0,size=x_test.shape))
x_test_noisy=np.clip(x_test_noisy,0.,1.)


# Designing Encoder
input_layer = Input(shape=(x_train_noisy.shape[1:]))
flatten = Flatten()(input_layer)
hidden = Dense(100, activation='relu')(flatten)
latent = Dense(256, activation='relu')(hidden)
encoder = Model(inputs=input_layer, outputs=latent, name='encoder')
print(encoder.summary())

######################################################################
input_layer_decoder = Input(shape=encoder.output.shape[1:])
upsampled = Dense(100, activation='relu')(input_layer_decoder)
upsampled1 = Dense(36300, activation='sigmoid')(upsampled)
constructed = Reshape((110, 110, 3))(upsampled1)
decoder = Model(inputs=input_layer_decoder, outputs=constructed, name='decoder')
print (decoder.summary())

autoencoder = Model(inputs=encoder.input, outputs=decoder(encoder.output), name='autoencoder')
print(autoencoder.summary())
autoencoder.compile(optimizer='adam', loss=losses.MeanSquaredError(),metrics=['accuracy'])
summary=autoencoder.fit(x_train_noisy, x_train, epochs=100, batch_size=128, validation_data=(x_test_noisy, x_test))
plt.plot(summary.history['loss'],label='loss')
plt.plot(summary.history['val_loss'],label='val_loss')
plt.legend(['loss', 'val_loss'])
plt.show()




fig,ax = plt.subplots(3,3,figsize=(10,15))
for i in range(3):
   idx=randint(0,x_train_noisy.shape[0])
   sample=x_train[idx]
   noisy_sample=x_train_noisy[idx]
   ax[i][0].imshow(sample,cmap='gray')
   ax[i][1].imshow(noisy_sample,cmap='gray')
   ax[i][2].imshow(autoencoder(np.expand_dims(noisy_sample,axis=0))[0], cmap='gray')

plt.show()
autoencoder.save('Denoising_autoencoder1.keras')