"""Trajectory and window adapters shared by the five model families."""

from functools import partial

import numpy as np
import torch
from torch.utils.data import Dataset
from poster.paths import TRAIN, VALID, episode, label_file, records, stats, train_view


def physical(task, obs):
    return (
        np.concatenate((obs[..., :2], obs[..., 4:6]), axis=-1)
        if task == "reacher-hard"
        else obs[..., :9]
    )


def sparse(states, goal, *, task):
    if task != "reacher-hard":
        return ((states[..., :2] - goal[..., :2]).norm(dim=-1) * 20 <= 1.0).float()
    q, g = states[..., :2], goal[..., :2]

    def tip(x):
        a = x.cumsum(-1)
        return 0.12 * torch.stack([a.cos().sum(-1), a.sin().sum(-1)], -1)

    return (
        ((q - g + torch.pi).remainder(2 * torch.pi) - torch.pi).norm(dim=-1).lt(0.2)
        & (tip(q) - tip(g)).norm(dim=-1).lt(0.05)
    ).float()


def reward_fn(kind, env_name, state_mean, state_std):
    if kind != "sparse":
        raise ValueError(kind)
    return partial(sparse, task=env_name)


class Trajectories:
    def __init__(self, condition, task, family, partitions):
        self.task, self.view = task, train_view(condition, family)
        self.episodes = [e for e in records(task) if e["partition"] in partitions]
        self.seq_lengths = [e["frames"] for e in self.episodes]
        self.action_dim, self.proprio_dim = 2, 1
        self.state_dim = 4 if task == "reacher-hard" else 9
        n, length = len(self.episodes), max(self.seq_lengths)
        self.states = torch.zeros(n, length, self.state_dim)
        self.actions = torch.zeros(n, length, 2)
        self.proprios = torch.zeros(n, length, 1)
        self.state_mean, self.state_std = (
            torch.zeros(self.state_dim),
            torch.ones(self.state_dim),
        )
        s = stats(condition, task)
        self.action_mean, self.action_std = (
            torch.tensor(s[k]) for k in ("action_mean", "action_std")
        )
        for i, e in enumerate(self.episodes):
            with np.load(label_file(task, e["index"])) as row:
                raw = torch.from_numpy(row["action"][1:, :2].copy())
                self.actions[i, : len(raw)] = (raw - self.action_mean) / self.action_std
                self.states[i, : e["frames"]] = torch.from_numpy(
                    physical(task, row["obs"]).copy()
                )

    def __len__(self):
        return len(self.episodes)

    def get_seq_length(self, i):
        return self.seq_lengths[i]

    def load_visual_frames(self, i, frames):
        array = np.load(
            episode(self.view, self.task, self.episodes[i]["index"]), mmap_mode="r"
        )
        return (
            torch.from_numpy(array[list(frames)])
            .permute(0, 3, 1, 2)
            .float()
            .div_(127.5)
            .sub_(1.0)
        )


def load_training_data(task, condition, **_):
    return {}, {
        name: Trajectories(condition, task, "tdmpc2", parts)
        for name, parts in (("train", TRAIN), ("valid", VALID))
    }


class Windows(Dataset):
    def __init__(self, trajectories):
        self.data = trajectories
        self.ends = np.cumsum([max(n - 25, 0) for n in trajectories.seq_lengths])

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        i = int(np.searchsorted(self.ends, index, side="right"))
        start = int(index - (self.ends[i - 1] if i else 0))
        frames = [start + 5 * k for k in range(4)]
        return self.data.load_visual_frames(i, frames), self.data.actions[
            i, start : start + 15
        ].reshape(3, 10)
