"""Official TerraTorch Prithvi backbone loading and fixed-length pooling."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from terratorch.registry import BACKBONE_REGISTRY


@dataclass(frozen=True)
class CheckpointInfo:
    model_id: str
    revision: str
    path: str
    sha256: str
    size_bytes: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint(model_config: dict[str, Any]) -> CheckpointInfo:
    model_id = model_config["model_id"]
    revision = HfApi().model_info(model_id).sha
    checkpoint = Path(
        hf_hub_download(
            repo_id=model_id,
            filename=model_config["checkpoint_filename"],
            revision=revision,
        )
    )
    return CheckpointInfo(model_id, revision, str(checkpoint), _sha256(checkpoint), checkpoint.stat().st_size)


class PrithviEncoder:
    """Frozen Prithvi Tiny-TL encoder returning final-layer token means."""

    def __init__(self, model_config: dict[str, Any], device: str | None = None):
        self.model_config = model_config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint = resolve_checkpoint(model_config)
        self._configure_determinism()
        self.model = BACKBONE_REGISTRY.build(
            model_config["registry_name"],
            pretrained=True,
            ckpt_path=self.checkpoint.path,
            out_indices=[11],
            num_frames=int(model_config.get("num_frames", model_config.get("input_shape", [1, 6, 1])[2])),
        )
        self.model.eval().to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _configure_determinism() -> None:
        torch.manual_seed(20260815)
        np.random.seed(20260815)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(20260815)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    @torch.inference_mode()
    def tokens(
        self,
        pixels: torch.Tensor,
        temporal_coords: torch.Tensor | None,
        location_coords: torch.Tensor | None,
    ) -> torch.Tensor:
        outputs = self.model(
            pixels.to(self.device),
            temporal_coords=None if temporal_coords is None else temporal_coords.to(self.device),
            location_coords=None if location_coords is None else location_coords.to(self.device),
        )
        if not isinstance(outputs, list) or len(outputs) != 1 or outputs[0].ndim != 3:
            raise RuntimeError(f"Unexpected TerraTorch backbone output structure: {type(outputs)}")
        return outputs[0]

    @torch.inference_mode()
    def encode(
        self,
        pixels: torch.Tensor,
        temporal_coords: torch.Tensor | None,
        location_coords: torch.Tensor | None,
        valid_patch_mask: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        tokens = self.tokens(pixels, temporal_coords, location_coords)
        expected_dim = int(self.model_config["expected_embedding_dim"])
        if tokens.shape[-1] != expected_dim:
            raise RuntimeError(f"Unexpected embedding width {tokens.shape[-1]} != {expected_dim}")
        patch_tokens = tokens[:, 1:, :]
        mask = valid_patch_mask.to(self.device)
        if mask.shape != patch_tokens.shape[:2]:
            raise RuntimeError(f"Patch mask shape {mask.shape} does not match tokens {patch_tokens.shape}")
        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1).to(patch_tokens.dtype)
        pooled = (patch_tokens * mask.unsqueeze(-1)).sum(dim=1) / denominator
        cls = tokens[:, 0, :]
        return (
            pooled.detach().cpu().numpy()[0].astype(np.float32),
            cls.detach().cpu().numpy()[0].astype(np.float32),
            tuple(tokens.shape),
        )
