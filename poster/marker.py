import numpy as np
from poster.envs import Reacher


class RenderPair:
    def __init__(self):
        from dm_control.mujoco.engine import Camera

        self.sim = Reacher(hidden=False)
        self.physics = self.sim.env.physics
        self.camera = Camera(self.physics, height=224, width=224, camera_id=0)
        self.group = self.physics.named.model.geom_group
        self.visible_group = int(self.group["target"])
        assert self.visible_group != 5 and not self.camera.option.geomgroup[5]

    def set_state(self, state):
        self.physics.data.qpos[:] = state[:2]
        self.physics.data.qvel[:] = state[2:]
        self.physics.forward()

    def remove_marker(self, source):
        visible = self.camera.render().copy()
        error = float(np.abs(visible.astype(np.int16) - source).mean())
        if error >= 2:
            raise ValueError(
                f"XL visible rendering does not reproduce recorded frame: MAE={error}"
            )
        self.group["target"] = 5
        try:
            hidden = self.camera.render()
        finally:
            self.group["target"] = self.visible_group
        changed = np.any(visible != hidden, axis=-1)
        result = source.copy()
        result[changed] = hidden[changed]
        return result, error, int(changed.sum())

    def close(self):
        self.camera._scene.free()
        self.sim.close()
