from pathlib import Path


class WallRenderer:
    """Geometry-based masks; neither source nor live non-wall pixels are recolored."""

    def __init__(self, task, root):
        import mujoco
        from paired_envs.ogbench.wrapper import OGBenchAgentEnv

        self.root = Path(root)
        self.env = OGBenchAgentEnv(
            "ogbench_point_" + task.removeprefix("og-point-"), image_size=224
        )
        self.videos = {}
        self.model = self.env._base.model
        self.original_rgba = self.model.mat_rgba.copy()
        self.wall_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "wall"
        )
        assert self.wall_id >= 0
        self.wall_ids = [
            i
            for i in range(self.model.ngeom)
            if (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            ).startswith("block_")
        ]
        assert self.wall_ids

    def reset(self, seed, state):
        self.model.mat_rgba[:] = self.original_rgba
        return self.env.reset(seed, state)

    def mask(self):
        import mujoco
        import numpy as np

        base = self.env._base
        viewer = base.custom_renderer
        if viewer is None:
            self.env._frame()
            viewer = base.custom_renderer
        viewer.enable_segmentation_rendering()
        try:
            viewer.update_scene(base.data, camera=base.custom_camera)
            seg = viewer.render()
        finally:
            viewer.disable_segmentation_rendering()
        return (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(
            seg[:, :, 0], self.wall_ids
        )

    def video(self, assignment, t):
        import numpy as np

        clip = assignment["clip"]
        if clip not in self.videos:
            # Bound the open memory maps; each process only needs a few clips at once.
            if len(self.videos) >= 4:
                self.videos.pop(next(iter(self.videos)))
            self.videos[clip] = np.load(
                self.root / "assets/video_hard" / f"video{clip}.npy", mmap_mode="r"
            )
        frames = self.videos[clip]
        return frames[(assignment["phase"] + int(t)) % len(frames)]

    def apply(self, original, assignment, t, mask=None):
        import numpy as np

        mode = assignment["mode"]
        mask = self.mask() if mask is None else mask
        if mode == "video_hard":
            replacement = self.video(assignment, t)
        else:
            raise ValueError(mode)
        result = original.copy()
        result[mask] = replacement[mask]
        assert np.array_equal(result[~mask], original[~mask])
        if mode == "video_hard":
            assert np.array_equal(result[mask], replacement[mask])
        return result

    def close(self):
        base = self.env._base
        if base.custom_renderer is not None:
            base.custom_renderer.close()
            base.custom_renderer = None
        self.env.close()


class EpisodeRuntime:
    """Same simulator, recorded-action clock and success rule as the parent campaign."""

    def __init__(self, task, root):
        self.renderer = WallRenderer(task, root)
        self.elapsed = 0

    def reset(self, case):
        import numpy as np

        self.assignment = case["appearance"]
        self.elapsed = 0
        obs, state = self.renderer.reset(
            case["simulator_seed"], np.asarray(case["initial_state"])
        )
        return self.renderer.apply(obs["visual"], self.assignment, 0), state

    def step_block(self, actions, case):
        import numpy as np

        obs, states = self.renderer.env.step(actions)
        self.elapsed += len(actions)
        result = self.renderer.env.evaluate(states[-1], np.asarray(case["goal_state"]))
        frame = self.renderer.apply(obs["visual"][-1], self.assignment, self.elapsed)
        return (
            frame,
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
        self.renderer.close()
