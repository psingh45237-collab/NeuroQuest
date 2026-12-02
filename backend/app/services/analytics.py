
class TrainingAnalytics:

    def __init__(self, training_history):
        self.training_history = training_history

    def get_episode_rewards(self):
        return [
            episode["total_reward"]
            for episode in self.training_history
        ]

    def get_moving_average(self, window=20):

        rewards = self.get_episode_rewards()
        moving_averages = []

        for i in range(len(rewards)):

            start = max(0, i - window + 1)
            recent_rewards = rewards[start:i + 1]

            average = sum(recent_rewards) / len(recent_rewards)

            moving_averages.append(round(average, 2))

        return moving_averages

    def get_success_rate_history(self):

        success_history = []
        successes = 0

        for i, episode in enumerate(self.training_history):

            if episode["successful"]:
                successes += 1

            success_rate = (successes / (i + 1)) * 100

            success_history.append(round(success_rate, 2))

        return success_history

    def get_episode_steps(self):
        return [
            episode["steps"]
            for episode in self.training_history
        ]

    def get_exploration_history(self):
        return [
            episode["epsilon"]
            for episode in self.training_history
        ]

    def get_dashboard_data(self):

        return {
            "total_episodes": len(self.training_history),
            "episode_rewards": self.get_episode_rewards(),
            "moving_average_rewards": self.get_moving_average(),
            "success_rate_history": self.get_success_rate_history(),
            "episode_steps": self.get_episode_steps(),
            "exploration_history": self.get_exploration_history()
        }
