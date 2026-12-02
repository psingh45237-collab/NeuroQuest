
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class MazeNavigationEnv(gym.Env):
    """
    Grid-based Maze Navigation environment.

    Actions:
    0 = Up
    1 = Right
    2 = Down
    3 = Left
    """

    def __init__(
        self,
        rows=5,
        cols=5,
        start=(0, 0),
        goal=(4, 4),
        walls=None,
        goal_reward=100,
        step_penalty=-1,
        wall_penalty=-5,
        max_steps=200
    ):
        super().__init__()

        if rows < 2 or cols < 2:
            raise ValueError("Maze dimensions must be at least 2x2.")

        self.rows = rows
        self.cols = cols
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.walls = {tuple(wall) for wall in (walls or [])}

        self.goal_reward = goal_reward
        self.step_penalty = step_penalty
        self.wall_penalty = wall_penalty
        self.max_steps = max_steps

        self._validate_positions()

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Discrete(
            self.rows * self.cols
        )

        self.action_names = {
            0: "Up",
            1: "Right",
            2: "Down",
            3: "Left"
        }

        self.position = self.start
        self.steps = 0

    def _validate_positions(self):
        def is_valid(position):
            row, col = position
            return 0 <= row < self.rows and 0 <= col < self.cols

        if not is_valid(self.start):
            raise ValueError("Start position is outside the maze.")

        if not is_valid(self.goal):
            raise ValueError("Goal position is outside the maze.")

        if self.start == self.goal:
            raise ValueError("Start and goal cannot be the same.")

        if self.start in self.walls or self.goal in self.walls:
            raise ValueError("Start and goal cannot be walls.")

        for wall in self.walls:
            if not is_valid(wall):
                raise ValueError(f"Wall position {wall} is outside the maze.")

    def _get_state(self):
        row, col = self.position
        return row * self.cols + col

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.position = self.start
        self.steps = 0

        return self._get_state(), {
            "position": self.position
        }

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Invalid action.")

        movements = {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1)
        }

        row, col = self.position
        dr, dc = movements[action]

        new_position = (row + dr, col + dc)

        self.steps += 1

        reward = self.step_penalty

        if (
            not (0 <= new_position[0] < self.rows)
            or not (0 <= new_position[1] < self.cols)
            or new_position in self.walls
        ):
            reward += self.wall_penalty
        else:
            self.position = new_position

        terminated = self.position == self.goal
        truncated = self.steps >= self.max_steps and not terminated

        if terminated:
            reward = self.goal_reward

        info = {
            "position": self.position,
            "action_name": self.action_names[action],
            "steps": self.steps,
            "reached_goal": terminated
        }

        return (
            self._get_state(),
            reward,
            terminated,
            truncated,
            info
        )

    def render(self):
        grid = []

        for row in range(self.rows):
            current_row = []

            for col in range(self.cols):
                position = (row, col)

                if position == self.position:
                    symbol = "A"
                elif position == self.start:
                    symbol = "S"
                elif position == self.goal:
                    symbol = "G"
                elif position in self.walls:
                    symbol = "#"
                else:
                    symbol = "."

                current_row.append(symbol)

            grid.append(" ".join(current_row))

        return "\n".join(grid)
