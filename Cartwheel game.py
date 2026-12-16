
import math
import random
import numpy as np
import pygame

pygame.init()
pygame.display.set_caption("Cartwheel Game")

screen = pygame.display.set_mode((800, 600))
clock = pygame.time.Clock()

road_img = pygame.image.load("road.png").convert()
road_img = pygame.transform.scale(road_img, (800, 600))

cart_img = pygame.image.load("cart.png").convert_alpha()
cart_img = pygame.transform.scale(cart_img, (250, 350))

raw_flag = pygame.image.load("flag.png").convert_alpha()
flag_img = pygame.transform.scale(raw_flag, (110, 240))

for px in range(flag_img.get_width()):
    for py in range(flag_img.get_height()):
        r, g, b, a = flag_img.get_at((px, py))
        if r > 220 and g > 220 and b > 220:
            flag_img.set_at((px, py), (255, 255, 255, 0))

alpha = 0.1
gamma = 0.99

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995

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

x_bins = np.linspace(-2.4, 2.4, 6)
x_dot_bins = np.linspace(-3, 3, 6)
theta_bins = np.linspace(-0.785, 0.785, 6)
theta_dot_bins = np.linspace(-4, 4, 6)

q_table = np.zeros((5, 5, 5, 5, 2))


def get_bin(value, boundaries):
    index = np.digitize(value, boundaries) - 1
    index = np.clip(index, 0, len(boundaries) - 2)
    return int(index)


def discretize_state(state):
    x_index = get_bin(state[0], x_bins)
    x_dot_index = get_bin(state[1], x_dot_bins)
    theta_index = get_bin(state[2], theta_bins)
    theta_dot_index = get_bin(state[3], theta_dot_bins)

    return (
        x_index,
        x_dot_index,
        theta_index,
        theta_dot_index
    )


def reset_environment():
    x = random.uniform(-0.05, 0.05)
    x_dot = random.uniform(-0.05, 0.05)
    theta = random.uniform(-0.05, 0.05)
    theta_dot = random.uniform(-0.05, 0.05)

    return x, x_dot, theta, theta_dot


def render_game(x, theta):
    rail_y = 575
    pole_y = 445

    cart_x = 400 + (x * (300 / x_threshold))
    pole_angle = -math.degrees(theta)

    cart_rect = cart_img.get_rect(midbottom=(cart_x, rail_y))

    offset = pygame.math.Vector2(
        0,
        (flag_img.get_height() / 2) - 18
    )

    rotated_offset = offset.rotate(-pole_angle)
    rotated_image = pygame.transform.rotate(flag_img, pole_angle)

    flag_rect = rotated_image.get_rect(
        center=(
            cart_x - rotated_offset.x,
            pole_y - rotated_offset.y
        )
    )

    screen.blit(road_img, (0, 0))
    screen.blit(cart_img, cart_rect)
    screen.blit(rotated_image, flag_rect)

    pygame.display.flip()


x, x_dot, theta, theta_dot = reset_environment()

running = True
episode = 1
episode_reward = 0
total_steps = 0

while running:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    state = (x, x_dot, theta, theta_dot)
    state_indices = discretize_state(state)

    if random.random() < epsilon:
        action = random.choice([0, 1])
    else:
        q_values = q_table[state_indices]
        action = int(np.argmax(q_values))

    force = force_mag if action == 1 else -force_mag

    costheta = math.cos(theta)
    sintheta = math.sin(theta)

    temp = (
        force + polemass_length * (theta_dot ** 2) * sintheta
    ) / total_mass

    thetaacc = (
        gravity * sintheta - costheta * temp
    ) / (
        length * (
            4.0 / 3.0 -
            masspole * (costheta ** 2) / total_mass
        )
    )

    xacc = (
        temp -
        polemass_length * thetaacc * costheta / total_mass
    )

    x = x + tau * x_dot
    x_dot = x_dot + tau * xacc
    theta = theta + tau * theta_dot
    theta_dot = theta_dot + tau * thetaacc

    next_state = (x, x_dot, theta, theta_dot)
    next_state_indices = discretize_state(next_state)

    done = bool(
        abs(x) > x_threshold or
        abs(theta) > theta_threshold_radians
    )

    reward = 0 if done else 1
    episode_reward += reward

    current_q = q_table[state_indices][action]

    if done:
        target = reward
    else:
        max_next_q = np.max(q_table[next_state_indices])
        target = reward + gamma * max_next_q

    q_table[state_indices][action] = (
        current_q + alpha * (target - current_q)
    )

    render_game(x, theta)

    if done:
        print(
            f"Episode: {episode} | "
            f"Reward: {episode_reward} | "
            f"Epsilon: {epsilon:.4f}"
        )

        episode += 1
        episode_reward = 0

        x, x_dot, theta, theta_dot = reset_environment()

    if epsilon > epsilon_min:
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    total_steps += 1

    clock.tick(60)

pygame.quit()
