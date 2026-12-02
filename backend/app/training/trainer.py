
class TrainingEngine:

    def __init__(self, environment, agent):
        self.environment = environment
        self.agent = agent

        self.training_history = []

    def train_episode(self):

        state, info = self.environment.reset()

        total_reward = 0
        steps = 0
        decisions = []

        terminated = False
        truncated = False

        while not terminated and not truncated:

            # Agent selects an action.
            action, explanation = self.agent.choose_action(state)

            # Environment executes the action.
            next_state, reward, terminated, truncated, info = (
                self.environment.step(action)
            )

            # Agent learns from the experience.
            learning_update = self.agent.learn(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                terminated=terminated
            )

            total_reward += reward
            steps += 1

            # Store actual decision information.
            decisions.append({
                "state": state,
                "position": info["position"],
                "action": action,
                "action_name": info["action_name"],
                "reward": reward,
                "decision": explanation,
                "learning_update": learning_update
            })

            state = next_state

        successful = terminated

        episode_result = {
            "episode": len(self.training_history) + 1,
            "total_reward": total_reward,
            "steps": steps,
            "successful": successful,
            "epsilon": self.agent.epsilon,
            "decisions": decisions
        }

        self.training_history.append(episode_result)

        # Reduce exploration after each episode.
        self.agent.decay_epsilon()

        return episode_result

    def train(self, episodes=100):

        results = []

        for _ in range(episodes):

            result = self.train_episode()
            results.append(result)

        return results

    def get_statistics(self):

        total_episodes = len(self.training_history)

        if total_episodes == 0:
            return {
                "total_episodes": 0,
                "success_rate": 0,
                "average_reward": 0,
                "average_steps": 0
            }

        successful_episodes = sum(
            episode["successful"]
            for episode in self.training_history
        )

        return {
            "total_episodes": total_episodes,
            "success_rate": (
                successful_episodes / total_episodes
            ) * 100,
            "average_reward": sum(
                episode["total_reward"]
                for episode in self.training_history
            ) / total_episodes,
            "average_steps": sum(
                episode["steps"]
                for episode in self.training_history
            ) / total_episodes
        }
