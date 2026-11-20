import gc
import os
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

csv_path = r'D:\5th Semester\Artificial Neural Networks and Deep Learning\Labs\Dataset\Images110.csv'

df = pd.read_csv(csv_path, header=None, usecols=range(1, 110 * 110 * 3 + 1), dtype='float32')
x_train = df.to_numpy().reshape(-1, 110, 110, 3)
del df
x_train /= 255.0
gc.collect()
# Hyperparameters
noise_dim = 100
num_examples_to_generate = 16
batch_size = 128
epochs = 3000
# 2) Build networks
def build_generator():
    model = models.Sequential([
        layers.Dense(55 * 55 * 64, input_shape=(noise_dim,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Reshape((55, 55, 64)),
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
# CHECKPOINT SETUP: saves generator, discriminator and both optimizers so training can resume
checkpoint_dir = Path("training_checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint = tf.train.Checkpoint(generator=generator,
                                 discriminator=discriminator,
                                 generator_optimizer=generator_optimizer,
                                 discriminator_optimizer=discriminator_optimizer)
checkpoint_manager = tf.train.CheckpointManager(checkpoint, str(checkpoint_dir), max_to_keep=3)
checkpoint_interval = 100
# CHECKPOINT RESTORE: if a previous checkpoint exists, load it and continue from there
start_epoch = 0
if checkpoint_manager.latest_checkpoint:
    checkpoint.restore(checkpoint_manager.latest_checkpoint)
    start_epoch = int(checkpoint_manager.latest_checkpoint.split('-')[-1]) * checkpoint_interval
    print(f'Restored from {checkpoint_manager.latest_checkpoint}, resuming at epoch {start_epoch}')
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
    generated_images = model(noise, training=False).numpy()
    fig = plt.figure(figsize=(8, 8))
    for i in range(generated_images.shape[0]):
        plt.subplot(4, 4, i + 1)
        plt.imshow(generated_images[i])
        plt.axis('off')
    save_dir = Path("generated_images")
    save_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_dir / f"image_at_epoch_{epoch:04d}.png")
    plt.close(fig)
    plt.close('all')
    del generated_images, fig
train_dataset = tf.data.Dataset.from_tensor_slices(x_train)
train_dataset = train_dataset.shuffle(buffer_size=len(x_train)).batch(batch_size).prefetch(1)
@tf.function
def train_step(image_batch):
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
    return gen_loss, disc_loss
def train(dataset, epochs):
    proc = psutil.Process(os.getpid())
    for epoch in range(start_epoch, epochs):
        for image_batch in dataset:
            gen_loss, disc_loss = train_step(image_batch)
        # Logging every epoch
        print(f'Epoch{epoch+1},Generator Loss:{gen_loss.numpy():.4f},'
              f'Discriminator Loss:{disc_loss.numpy():.4f},'
              f'RAM:{proc.memory_info().rss / 1e9:.2f}GB')
        generate_and_save_images(generator, epoch + 1)
        # CHECKPOINT SAVE: every checkpoint_interval epochs
        if (epoch + 1) % checkpoint_interval == 0:
            checkpoint_manager.save(checkpoint_number=(epoch + 1) // checkpoint_interval)
            print(f'Checkpoint saved at epoch {epoch+1}')
        gc.collect()
# Run training
train(train_dataset, epochs)
# FINAL SAVE: full models after training
generator.save('generator.keras')
discriminator.save('discriminator.keras')
#####################################################
def show_real_and_fake_images(generator, dataset, num_images=10):
    real_images = next(iter(dataset))
    real_images = real_images[:num_images]
    noise = tf.random.normal([num_images, noise_dim])
    fake_images = generator(noise, training=False)
    plt.figure(figsize=(20, 5))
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