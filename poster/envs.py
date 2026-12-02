"""Live environments used by the shared 15-action planner."""

import numpy as np

from poster.paths import WORK


class Reacher:
    def __init__(self, hidden=True):
        from dm_control import suite
        from dm_control.suite.wrappers import action_scale

        self.env = action_scale.Wrapper(
            suite.load(
                "reacher", "hard", task_kwargs={"random": 0}, visualize_reward=False
            ),
            minimum=-1.0,
            maximum=1.0,
        )
        self.env.reset()
        self.hidden = hidden
        self.elapsed = 0

    def state(self):
        p = self.env.physics
        return np.r_[p.data.qpos.copy(), p.data.qvel.copy()]

    def render(self):
        p = self.env.physics
        groups = p.named.model.geom_group
        original = int(groups["target"])
        try:
            if self.hidden:
                groups["target"] = 5
            return p.render(224, 224, camera_id=0)
        finally:
            groups["target"] = original

    def reset(self, case):
        seed = case["simulator_seed"]
        np.random.seed(seed)
        self.env.task.random.seed(seed)
        self.env.reset()
        p = self.env.physics
        p.named.model.geom_pos["target", :2] = case["native_target"]
        with p.reset_context():
            p.data.qpos[:] = case["initial_state"][:2]
            p.data.qvel[:] = case["initial_state"][2:]
        self.elapsed = 0
        return self.render(), self.state()

    def step_block(self, actions, case):
        ended = False
        for count, a in enumerate(actions, start=1):
            for _ in range(2):
                ended |= self.env.step(
                    np.asarray(a, dtype=self.env.action_spec().dtype)
                ).last()
            if ended:
                break
        self.elapsed += count
        state = self.state()
        q, goal = state[:2], np.array(case["goal_state"][:2])

        def tip(angles):
            angles = angles.cumsum()
            return 0.12 * np.array([np.cos(angles).sum(), np.sin(angles).sum()])

        success = (
            np.linalg.norm((q - goal + np.pi) % (2 * np.pi) - np.pi) < 0.2
            and np.linalg.norm(tip(q) - tip(goal)) < 0.05
        )
        return (
            self.render(),
            state,
            dict(
                executed=count,
                success=bool(success),
                terminated=False,
                truncated=bool(ended or self.elapsed >= case["budget"]),
            ),
        )

    def close(self):
        self.env.physics.free()
        self.env.close()


def make(condition, task):
    if condition == "hidden":
        return Reacher()
    if condition == "walls":
        from poster.wall import EpisodeRuntime

        return EpisodeRuntime(task, WORK)
    from poster.maze import EpisodeRuntime

    return EpisodeRuntime(task)
