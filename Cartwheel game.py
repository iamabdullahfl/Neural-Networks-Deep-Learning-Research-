import math
import random
from collections import deque
import numpy as np
import pygame
from tensorflow.keras.models import Sequential, clone_model
from tensorflow.keras.layers import Dense, Flatten, Conv2D, Input
from tensorflow.keras.optimizers import Adam

pygame.init()
pygame.display.set_caption("Cartwheel Game")

screen = pygame.display.set_mode((800, 600))
clock = pygame.time.Clock()

road_img = pygame.image.load('road.png').convert()
road_img = pygame.transform.scale(road_img, (800, 600))

cart_img = pygame.image.load('cart.png').convert_alpha()
cart_img = pygame.transform.scale(cart_img, (250, 350))

raw_flag = pygame.image.load('flag.png').convert_alpha()
flag_img = pygame.transform.scale(raw_flag, (110, 240))
for x in range(flag_img.get_width()):
    for y in range(flag_img.get_height()):
        r, g, b, a = flag_img.get_at((x, y))
        if r > 220 and g > 220 and b > 220:
            flag_img.set_at((x, y), (255, 255, 255, 0))

model = Sequential()
model.add(Input(shape=(84, 84, 4)))
model.add(Conv2D(32, kernel_size=(8, 8), strides=(4, 4), activation='relu'))
model.add(Conv2D(64, kernel_size=(4, 4), strides=(2, 2), activation='relu'))
model.add(Conv2D(64, kernel_size=(3, 3), strides=(1, 1), activation='relu'))
model.add(Flatten())
model.add(Dense(512, activation='relu'))
model.add(Dense(2, activation='linear'))
model.compile(optimizer=Adam(learning_rate=0.00025), loss='mse')

target_model = clone_model(model)
target_model.set_weights(model.get_weights())

memory = deque(maxlen=10000)
frame_stack = deque(maxlen=4)

gamma = 0.99
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995
batch_size = 32
step_count = 0

gravity = 9.8
masscart = 1.0
masspole = 0.1
total_mass = masscart + masspole
length = 0.5
polemass_length = masspole * length
force_mag = 10.0
tau = 0.02

x_threshold = 2.4
theta_threshold_radians = math.radians(45)

x = random.uniform(-0.05, 0.05)
x_dot = random.uniform(-0.05, 0.05)
theta = random.uniform(-0.05, 0.05)
theta_dot = random.uniform(-0.05, 0.05)

rail_y = 575
pole_y = 445

cart_x = 400 + (x * (300 / x_threshold))
pole_angle = -math.degrees(theta)
cart_rect = cart_img.get_rect(midbottom=(cart_x, rail_y))
offset = pygame.math.Vector2(0, (flag_img.get_height() / 2) - 18)
rotated_offset = offset.rotate(-pole_angle)
rotated_image = pygame.transform.rotate(flag_img, pole_angle)
flag_rect = rotated_image.get_rect(center=(cart_x - rotated_offset.x, pole_y - rotated_offset.y))

screen.blit(road_img, (0, 0))
screen.blit(cart_img, cart_rect)
screen.blit(rotated_image, flag_rect)
pygame.display.update()

small_surf = pygame.transform.smoothscale(screen, (84, 84))
gray_frame = np.mean(pygame.surfarray.array3d(small_surf), axis=2, dtype=np.float32) / 255.0
gray_frame = np.transpose(gray_frame, (1, 0))
for _ in range(4):
    frame_stack.append(gray_frame)
state = np.stack(frame_stack, axis=-1)

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    if random.random() < epsilon:
        action = random.choice([0, 1])
    else:
        q_values = model(state[None, ...], training=False).numpy()[0]
        action = int(np.argmax(q_values))

    force = force_mag if action == 1 else -force_mag

    costheta = math.cos(theta)
    sintheta = math.sin(theta)

    temp = (force + polemass_length * (theta_dot ** 2) * sintheta) / total_mass
    thetaacc = (gravity * sintheta - costheta * temp) / (
        length * (4.0 / 3.0 - masspole * (costheta ** 2) / total_mass)
    )
    xacc = temp - polemass_length * thetaacc * costheta / total_mass

    x = x + tau * x_dot
    x_dot = x_dot + tau * xacc
    theta = theta + tau * theta_dot
    theta_dot = theta_dot + tau * thetaacc

    done = bool(abs(x) > x_threshold or abs(theta) > theta_threshold_radians)
    reward = 0.0 if done else 1.0

    if done:
        x = random.uniform(-0.05, 0.05)
        x_dot = random.uniform(-0.05, 0.05)
        theta = random.uniform(-0.05, 0.05)
        theta_dot = random.uniform(-0.05, 0.05)

    cart_x = 400 + (x * (300 / x_threshold))
    pole_angle = -math.degrees(theta)
    pole_x = cart_x

    cart_rect = cart_img.get_rect(midbottom=(cart_x, rail_y))
    offset = pygame.math.Vector2(0, (flag_img.get_height() / 2) - 18)
    rotated_offset = offset.rotate(-pole_angle)
    rotated_image = pygame.transform.rotate(flag_img, pole_angle)
    flag_rect = rotated_image.get_rect(center=(pole_x - rotated_offset.x, pole_y - rotated_offset.y))

    screen.blit(road_img, (0, 0))
    screen.blit(cart_img, cart_rect)
    screen.blit(rotated_image, flag_rect)

    pygame.display.update()

    small_surf = pygame.transform.smoothscale(screen, (84, 84))
    gray_frame = np.mean(pygame.surfarray.array3d(small_surf), axis=2, dtype=np.float32) / 255.0
    gray_frame = np.transpose(gray_frame, (1, 0))
    if done:
        for _ in range(4):
            frame_stack.append(gray_frame)
    else:
        frame_stack.append(gray_frame)
    next_state = np.stack(frame_stack, axis=-1)

    memory.append((state, action, reward, next_state, done))
    state = next_state
    step_count += 1

    if len(memory) >= batch_size:
        batch = random.sample(memory, batch_size)
        states = np.array([item[0] for item in batch])
        actions = np.array([item[1] for item in batch])
        rewards = np.array([item[2] for item in batch])
        next_states = np.array([item[3] for item in batch])
        dones = np.array([item[4] for item in batch], dtype=np.float32)

        target_q = model(states, training=False).numpy()
        next_q = target_model(next_states, training=False).numpy()
        max_next_q = np.max(next_q, axis=1)

        target_q[np.arange(batch_size), actions] = rewards + gamma * max_next_q * (1.0 - dones)
        model.train_on_batch(states, target_q)

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    if step_count % 500 == 0:
        target_model.set_weights(model.get_weights())

    clock.tick(60)

pygame.quit()
