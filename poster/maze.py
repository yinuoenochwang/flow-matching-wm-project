class EpisodeRuntime:
    def __init__(self, task):
        from paired_envs.ogbench.wrapper import OGBenchAgentEnv

        self.env = OGBenchAgentEnv(
            "ogbench_point_" + task.removeprefix("og-point-"), image_size=224
        )

    def reset(self, case):
        import numpy as np

        obs, state = self.env.reset(
            case["simulator_seed"], np.asarray(case["initial_state"])
        )
        self.elapsed = 0
        return obs["visual"], state

    def step_block(self, actions, case):
        import numpy as np

        obs, states = self.env.step(actions)
        self.elapsed += len(actions)
        result = self.env.evaluate(states[-1], np.asarray(case["goal_state"]))
        return (
            obs["visual"][-1],
            states[-1],
            dict(
                success=bool(result.success),
                executed=len(actions),
                terminated=False,
                truncated=self.elapsed >= case["budget"],
                distance=float(result.metrics["state_dist"]),
            ),
        )

    def close(self):
        self.env.close()
