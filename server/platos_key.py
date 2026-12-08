"""
Plato's Key: Closed-form orthogonal Procrustes + global scale alignment between
two LLM hidden-state spaces (Hazy Research, Nov 2026:
https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).

Given paired hidden states H_src in R^{N x d_s} and H_tgt in R^{N x d_t}
(typically d_s == d_t, or padded to max(d_s, d_t)):

    min_{R^T R = I, s > 0} || s * (H_src - mu_s) @ R - (H_tgt - mu_t) ||_F^2

Closed-form solution via SVD of M = H_src_c^T @ H_tgt_c = U Sigma V^T:
    R = U @ V^T
    s = trace(Sigma) / ||H_src_c||_F^2

Usage:
    # Fit alignment from saved hidden-state tensors or in-memory calibration runs
    key = fit_procrustes_key(H_src, H_tgt, center=True)
    key.save("platos_key_layer16.pt")

    # Apply to new source activations or attach as a forward hook
    H_aligned = key.transform(H_new)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch


@dataclass
class ProcrustesKey:
    """Closed-form orthogonal rotation + global scale (Plato's Key)."""

    rotation: torch.Tensor  # [d_src, d_tgt] orthonormal columns/rows
    scale: float
    src_mean: torch.Tensor  # [d_src]
    tgt_mean: torch.Tensor  # [d_tgt]
    center: bool = True
    layer_idx: int = -1

    def to(self, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> "ProcrustesKey":
        return ProcrustesKey(
            rotation=self.rotation.to(device=device, dtype=dtype or self.rotation.dtype),
            scale=self.scale,
            src_mean=self.src_mean.to(device=device, dtype=dtype or self.src_mean.dtype),
            tgt_mean=self.tgt_mean.to(device=device, dtype=dtype or self.tgt_mean.dtype),
            center=self.center,
            layer_idx=self.layer_idx,
        )

    def transform(self, h_src: torch.Tensor) -> torch.Tensor:
        """Map source hidden states [..., d_src] into target hidden-state space [..., d_tgt]."""
        orig_dtype = h_src.dtype
        x = h_src.to(self.rotation.dtype)
        if self.center:
            x = x - self.src_mean
        y = self.scale * (x @ self.rotation)
        if self.center:
            y = y + self.tgt_mean
        return y.to(orig_dtype)

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "rotation": self.rotation.cpu(),
                "scale": self.scale,
                "src_mean": self.src_mean.cpu(),
                "tgt_mean": self.tgt_mean.cpu(),
                "center": self.center,
                "layer_idx": self.layer_idx,
            },
            str(path),
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "ProcrustesKey":
        d = torch.load(str(path), map_location=map_location, weights_only=True)
        return cls(**d)


def fit_procrustes_key(
    h_src: torch.Tensor,
    h_tgt: torch.Tensor,
    center: bool = True,
    layer_idx: int = -1,
) -> tuple[ProcrustesKey, dict]:
    """
    Fit closed-form orthogonal Procrustes map + global scale in float64 for numerical stability.

    Args:
        h_src: [N, d_src] source model hidden states
        h_tgt: [N, d_tgt] target model hidden states (same N)
        center: whether to mean-center before orthogonal alignment
        layer_idx: optional metadata tag for the decoder layer index

    Returns:
        (ProcrustesKey, metrics_dict)
    """
    assert h_src.ndim == 2 and h_tgt.ndim == 2, "Expected 2D tensors [N, d]"
    assert h_src.shape[0] == h_tgt.shape[0], f"Sample count mismatch: {h_src.shape[0]} vs {h_tgt.shape[0]}"

    x = h_src.detach().to(dtype=torch.float64, device="cpu")
    y = h_tgt.detach().to(dtype=torch.float64, device="cpu")

    if center:
        src_mean = x.mean(dim=0)
        tgt_mean = y.mean(dim=0)
        xc = x - src_mean
        yc = y - tgt_mean
    else:
        src_mean = torch.zeros(x.shape[1], dtype=torch.float64)
        tgt_mean = torch.zeros(y.shape[1], dtype=torch.float64)
        xc, yc = x, y

    # Cross-covariance M = X^T Y = U Sigma V^T
    m = xc.T @ yc
    u, s_vals, vh = torch.linalg.svd(m, full_matrices=False)
    rotation = u @ vh

    denom = (xc * xc).sum().item()
    scale = float(s_vals.sum().item() / max(denom, 1e-12))

    key = ProcrustesKey(
        rotation=rotation.to(torch.float32),
        scale=scale,
        src_mean=src_mean.to(torch.float32),
        tgt_mean=tgt_mean.to(torch.float32),
        center=center,
        layer_idx=layer_idx,
    )

    with torch.no_grad():
        pred = key.transform(h_src.detach().to(torch.float32).cpu())
        tgt32 = h_tgt.detach().to(torch.float32).cpu()
        cos = torch.nn.functional.cosine_similarity(pred, tgt32, dim=-1).mean().item()
        rel_l2 = (torch.linalg.norm(pred - tgt32) / torch.linalg.norm(tgt32).clamp_min(1e-12)).item()

    metrics = {
        "n_samples": int(h_src.shape[0]),
        "d_src": int(h_src.shape[1]),
        "d_tgt": int(h_tgt.shape[1]),
        "scale": round(scale, 6),
        "mean_cosine_sim": round(cos, 6),
        "relative_l2_err": round(rel_l2, 6),
    }
    return key, metrics


class PlatosKeyHook:
    """
    Forward hook that blends aligned donor hidden states into a frozen target
    decoder layer: h_out = (1 - alpha) * h_tgt + alpha * key.transform(h_donor).
    """

    def __init__(self, key: ProcrustesKey, alpha: float = 1.0):
        self.key = key
        self.alpha = alpha
        self.donor_hidden: Optional[torch.Tensor] = None

    def set_donor_hidden(self, h_donor: Optional[torch.Tensor]) -> None:
        self.donor_hidden = h_donor

    def __call__(self, _module, _inputs, output):
        if self.donor_hidden is None or self.alpha <= 0.0:
            return output
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        aligned = self.key.to(h.device, h.dtype).transform(self.donor_hidden.to(h.device, h.dtype))
        blended = (1.0 - self.alpha) * h + self.alpha * aligned
        if is_tuple:
            return (blended,) + output[1:]
        return blended


if __name__ == "__main__":
    # Quick synthetic self-test: recover a known random orthogonal rotation + scale
    torch.manual_seed(42)
    N, D = 256, 128
    h_src = torch.randn(N, D)
    q, _ = torch.linalg.qr(torch.randn(D, D))
    true_scale = 1.37
    bias = torch.randn(D) * 0.25
    h_tgt = true_scale * (h_src @ q) + bias

    key, stats = fit_procrustes_key(h_src, h_tgt, center=True, layer_idx=16)
    print("Plato's Key synthetic recovery test:", stats)
    assert abs(stats["scale"] - true_scale) < 1e-4, f"Unexpected scale: {stats['scale']}"
    assert stats["mean_cosine_sim"] > 0.99999, f"Unexpected cosine sim: {stats['mean_cosine_sim']}"
    print("PASS")
