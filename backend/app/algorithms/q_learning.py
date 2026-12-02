
import numpy as np


class QLearningAgent:
    """
    Tabular Q-Learning agent with explainable decisions.
    """

    def __init__(
        self,
        state_size,
        action_size,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995
    ):
        self.state_size = state_size
        self.action_size = action_size

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Each row represents a state.
        # Each column represents an action.
        self.q_table = np.zeros(
            (state_size, action_size),
            dtype=np.float64
        )

    def choose_action(self, state):
        """
        Select an action using epsilon-greedy exploration.
        Also returns information explaining the decision.
        """

        q_values = self.q_table[state].copy()

        exploring = np.random.random() < self.epsilon

        if exploring:
            action = np.random.randint(self.action_size)
            decision_type = "exploration"
            explanation = (
                "The agent is exploring by selecting "
                "a random action."
            )
        else:
            action = int(np.argmax(q_values))
            decision_type = "exploitation"
            explanation = (
                "The agent selected the action with "
                "the highest estimated Q-value."
            )

        return action, {
            "decision_type": decision_type,
            "q_values": q_values.tolist(),
            "selected_action": action,
            "epsilon": self.epsilon,
            "explanation": explanation
        }

    def learn(
        self,
        state,
        action,
        reward,
        next_state,
        terminated
    ):
        """
        Update the Q-table using the Q-Learning formula.
        """

        current_q = self.q_table[state, action]

        if terminated:
            future_q = 0.0
        else:
            future_q = np.max(self.q_table[next_state])

        target = reward + self.discount_factor * future_q

        self.q_table[state, action] += (
            self.learning_rate * (target - current_q)
        )

        return {
            "old_q_value": float(current_q),
            "new_q_value": float(self.q_table[state, action]),
            "reward": float(reward),
            "future_q_value": float(future_q),
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor
        }

    def decay_epsilon(self):
        """
        Gradually reduce random exploration.
        """

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def reset_learning(self):
        """
        Reset learned values and exploration rate.
        """

        self.q_table.fill(0)
        self.epsilon = 1.0
