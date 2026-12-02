import torch


def load_source(path):
    import tensordict
    from tensordict._reductions import _make_td

    with torch.serialization.safe_globals([tensordict.TensorDict, _make_td]):
        return torch.load(path, map_location="cpu", weights_only=True)
