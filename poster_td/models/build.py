import inspect, logging
from collections.abc import Mapping
from typing import Any
import hydra
from poster_td.models.base import Decoder, Head
log = logging.getLogger(__name__)

def build_head(
    head_cfg: Mapping[str, Any], *, emb_dim: int, encoder_cfg: Mapping[str, Any]
) -> Head:
    """Decoders are sized from the encoder's token width; every other head sizes
    itself from config. Shared by every model family that carries heads.

    A decoder that can invert the encoder's projector (``projector_cfg`` in its
    signature, e.g. ``VQVAEDecoder``) receives the projector's conv layers; any
    other decoder is built from ``emb_dim`` alone.
    """
    kwargs: dict[str, Any] = {}
    cls = hydra.utils.get_class(head_cfg["_target_"])
    if issubclass(cls, Decoder):
        kwargs["emb_dim"] = emb_dim
        projector_cfg = encoder_cfg.get("projector")
        inverts_projector = "projector_cfg" in inspect.signature(cls.__init__).parameters
        if projector_cfg is not None and "conv_layers" in projector_cfg and inverts_projector:
            kwargs["projector_cfg"] = projector_cfg
            log.info("Passing projector_cfg to the decoder")
    return hydra.utils.instantiate(head_cfg, _recursive_=False, **kwargs)
