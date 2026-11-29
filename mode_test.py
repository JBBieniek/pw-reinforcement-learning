import ale_py
import gymnasium as gym
from gymnasium.utils.play import play
import pygame

gym.register_envs(ale_py)

# Select mode to test:
#  0: Standard          16: Timed
#  4: Steerable         20: Timed + Steerable
#  8: Catch             24: Timed + Catch
# 12: Invisible Wall    28: Timed + Invisible
# 32: Breakthru         36: Breakthru + Steerable
# 40: Breakthru + Catch 44: Breakthru + Invisible
MODE = 32  # <-- Change this value to switch modes

# Atari Breakout discrete actions:
# 0 = NOOP, 1 = FIRE (serve / hold catch), 2 = RIGHT, 3 = LEFT
KEY_MAPPINGS = {
    (pygame.K_SPACE,): 1,                    # Fire / Serve / Catch
    (pygame.K_RIGHT,): 2,                    # Move Right
    (pygame.K_LEFT,): 3,                     # Move Left
    (pygame.K_SPACE, pygame.K_RIGHT): 2,     # Move Right while holding Fire
    (pygame.K_SPACE, pygame.K_LEFT): 3,      # Move Left while holding Fire
}

env = gym.make("ALE/Breakout-v5", mode=MODE, render_mode="rgb_array", difficulty=0)

print(f"Playing Mode {MODE}...")
print("Controls: LEFT / RIGHT arrow keys to move, SPACE to serve / catch.")

play(env, keys_to_action=KEY_MAPPINGS, fps=15)