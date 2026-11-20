import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path
dataset = pd.read_csv('Dataset/Images110.csv', header=None)
x = dataset.drop(0, axis=1).values.astype('float32').reshape(-1, 110, 110, 3)
x_train, x_test = np.split(x, [int(0.8 * len(x))])
x_train = x_train / 255.0
x_test = x_test / 255.0
# Hyperparameters
noise_dim = 100
num_examples_to_generate = 16
batch_size = 128
epochs = 10
# 2) Build networks
def build_generator():
    model = models.Sequential([
        layers.Dense(55 * 55 * 256, input_shape=(noise_dim,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Reshape((55, 55, 256)),
        layers.Conv2DTranspose(128, (5, 5), strides=(1, 1), padding='same'),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same'),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Conv2DTranspose(3, (5, 5), strides=(1, 1), padding='same', activation='sigmoid')
    ])
    return model
##########################################################################################################
def build_discriminator():
    model = models.Sequential([
        layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same', input_shape=[110, 110, 3]),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        layers.Flatten(),
        layers.Dense(1)
    ])
    return model
#########################################################################################
generator = build_generator()
discriminator = build_discriminator()
generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)
############################################
def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)
###########################################
def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    return real_loss + fake_loss
######################################################################
def generate_and_save_images(model, epoch):
    noise = tf.random.normal([num_examples_to_generate, noise_dim])
    generated_images = model(noise, training=False)
    plt.figure(figsize=(4, 4))
    for i in range(generated_images.shape[0]):
        plt.subplot(4, 4, i + 1)
        img = generated_images[i]
        plt.imshow(img)
        plt.axis('off')
    # Save to a portable path
    save_dir = Path("generated_images")
    save_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_dir / f"image_at_epoch_{epoch:04d}.png")
    plt.close()
train_dataset = tf.data.Dataset.from_tensor_slices(x_train)
train_dataset = train_dataset.shuffle(buffer_size=60000).batch(batch_size)
def train(dataset, epochs):
    for epoch in range(epochs):
        for image_batch in dataset:
            curr_batch_size = tf.shape(image_batch)[0]
            # Train discriminator
            noise = tf.random.normal([curr_batch_size, noise_dim])
            with tf.GradientTape() as disc_tape:
                generated_images = generator(noise, training=True)
                real_output = discriminator(image_batch, training=True)
                fake_output = discriminator(generated_images, training=True)
                disc_loss = discriminator_loss(real_output, fake_output)
            grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
            discriminator_optimizer.apply_gradients(zip(grads, discriminator.trainable_variables))
            # Train generator
            noise = tf.random.normal([curr_batch_size, noise_dim])
            with tf.GradientTape() as gen_tape:
                generated_images = generator(noise, training=True)
                fake_output = discriminator(generated_images, training=True)
                gen_loss = generator_loss(fake_output)
            grads = gen_tape.gradient(gen_loss, generator.trainable_variables)
            generator_optimizer.apply_gradients(zip(grads, generator.trainable_variables))
        # Logging every epoch
        print(f'Epoch{epoch+1},Generator Loss:{gen_loss.numpy():.4f},'
              f'Discriminator Loss:{disc_loss.numpy():.4f}')
        generate_and_save_images(generator, epoch + 1)
# Run training
train(train_dataset, epochs)
#####################################################
def show_real_and_fake_images(generator, dataset, num_images=10):
    real_images = next(iter(dataset))
    real_images = real_images[:num_images]
    noise = tf.random.normal([num_images, noise_dim])
    fake_images = generator(noise, training=False)
    plt.figure(figsize=(10, 4))
    for i in range(num_images):
        plt.subplot(2, num_images, i + 1)
        plt.imshow(real_images[i])
        plt.axis('off')
        plt.title("Real")
    for i in range(num_images):
        plt.subplot(2, num_images, num_images + i + 1)
        plt.imshow(fake_images[i])
        plt.axis('off')
        plt.title("Fake")
    plt.tight_layout()
    plt.show()
show_real_and_fake_images(generator, train_dataset)