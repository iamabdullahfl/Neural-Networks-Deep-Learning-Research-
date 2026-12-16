import numpy as np
import gym
from typing import Optional
############################
class GridWorldEnv(gym.Env):
    def __init__(self,size:int=5):  # self means use same class instances
        self.size = size # self.size is size of gym
        self._agent_location = np.array([-1,-1],dtype=np.int32) # -1,-1 means we dont set the value yet, -1-1 is not the location of agent
        self._target_location = np.array([-1,-1],dtype=np.int32)
        # loc and target are part of observation
        self.observation_space = gym.spaces.Dict(
            {
                "agent":gym.spaces.Box(0,size-1,shape=(2,),dtype=int), #0 to size-1 range, shape is in 1 dimension
                "target": gym.spaces.Box(0,size-1,shape=(2,),dtype=int),
            }
        )
        self.action_space = gym.spaces.Discrete(4)
        self._action_to_direction ={
            0: np.array([1,0]), # action -> right
            1: np.array([0,1]), # action -> up
            2: np.array([-1,0]), # action -> left
            3: np.array([0,-1]) # action -> down
        }
        #-------------------------------------------------------------------------
    def _get_obs(self):
        return{"agent":self._agent_location,"target":self._target_location}
    # -------------------------------------------------------------------------
    def _get_info(self):  # agent target sy kitna dour hy
        return {"distance":np.linalg.norm(self._agent_location - self._target_location,ord=1)} # ord means norm
        #####################################################################
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        # Randomly place agent and target, ensuring they are not the same
        self._agent_location = self.np_random.integers(0, self.size, size=2, dtype=np.int32)
        self._target_location = self.np_random.integers(0, self.size, size=2, dtype=np.int32)
        while np.array_equal(self._agent_location, self._target_location):
            self._target_location = self.np_random.integers(0, self.size, size=2, dtype=np.int32)
        return self._get_obs(), self._get_info()
    ###########################################################################
    def step(self, action: int):
        # Clip action to valid range
        action = int(action)
        if action not in self._action_to_direction:
            raise ValueError(f"Invalid action: {action}")
        move = self._action_to_direction[action]
        new_pos = self._agent_location + move
        # Keep agent inside grid
        new_pos = np.clip(new_pos, 0, self.size - 1)
        self._agent_location = new_pos
        done = bool(np.array_equal(self._agent_location, self._target_location))
        reward = 1 if done else -0.01  # small step penalty, +1 on reach (customizable)
        info = self._get_info()
        return self._get_obs(), reward, done, False, info  # Gym 0.26+ uses (obs, reward, done, truncate, info)
#################################################################
    def render(self, mode="human"):
        # Simple textual render
        grid = [["." for _ in range(self.size)] for _ in range(self.size)]
        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])
        tx, ty = int(self._target_location[0]), int(self._target_location[1])
        grid[ty][tx] = "T"  # target
        grid[ay][ax] = "A"  # agent
        lines = [" ".join(row) for row in grid]
        print("\n".join(lines))
        print()
#############################################################
    def close(self):
        pass
env=GridWorldEnv(size=5)