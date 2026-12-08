"""Decoupled appearance branch: constant colour, SH1 and SH2 (v0.5).

The branch only maps *primitive-local appearance parameters* and the *view
direction* to an RGB colour.  It never touches centre, frame, scale, thickness
or density: geometry stays in the geometry branch (see ``training_regimes``).

Feature layout (per primitive, row-major over the SH basis):

* ``constant`` : ``[r, g, b]``                                    3 params
* ``sh1``      : ``[c0_rgb, c_x_rgb, c_y_rgb, c_z_rgb]``         12 params
* ``sh2``      : the 9 real SH coefficients per channel           27 params

The basis follows the standard real spherical harmonics scaled so that a
direction-independent term equals ``Y_0 = 0.28209479``; initialising all
non-constant coefficients to zero therefore reproduces the constant-colour model
exactly at step 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

Y0 = 0.2820947918
SH_MODES: tuple[str, ...] = ("constant", "sh1", "sh2")
_BASIS_PER_MODE = {"constant": 1, "sh1": 4, "sh2": 9}


def sh_basis(directions: torch.Tensor, degree: int = 0) -> torch.Tensor:
    """Real SH basis ``Y_k(d)`` up to ``degree`` for unit directions ``(R, 3)``."""
    d = directions / torch.clamp(torch.linalg.norm(directions, dim=1, keepdim=True), min=1e-30)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    terms = [torch.full_like(x, Y0)]
    if degree >= 1:
        terms += [0.4886025119 * y, 0.4886025119 * z, 0.4886025119 * x]
    if degree >= 2:
        terms += [
            1.0925484306 * x * y,
            1.0925484306 * y * z,
            0.3153915653 * (3.0 * z * z - 1.0),
            1.0925484306 * x * z,
            0.5462742153 * (x * x - y * y),
        ]
    return torch.stack(terms, dim=1)                                    # (R, K)


@dataclass
class AppearanceBranch:
    """``evaluate`` maps (N features, R directions) -> (R, N, 3) colours."""

    mode: str = "constant"
    sh_degree: int = 0

    def __post_init__(self) -> None:
        if self.mode not in SH_MODES:
            raise ValueError(f"unknown appearance mode {self.mode!r}")
        self.sh_degree = {"constant": 0, "sh1": 1, "sh2": 2}[self.mode]

    # ---- static properties -------------------------------------------
    @property
    def basis_size(self) -> int:
        return _BASIS_PER_MODE[self.mode]

    @property
    def feature_dim(self) -> int:
        return 3 * self.basis_size

    def parameter_count(self, n_primitives: int) -> int:
        return int(n_primitives) * self.feature_dim

    def describe(self) -> dict[str, Any]:
        return {"mode": self.mode, "sh_degree": int(self.sh_degree),
                "basis_size": self.basis_size, "feature_dim": self.feature_dim}

    # ---- initialisation ----------------------------------------------
    def init_features(self, colors: np.ndarray) -> np.ndarray:
        """Start from the exact constant-colour solution (non-DC terms zero)."""
        c = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
        n = c.shape[0]
        features = np.zeros((n, self.feature_dim), dtype=np.float64)
        features[:, :3] = c / Y0
        return features

    # ---- evaluation ---------------------------------------------------
    def evaluate(
        self, features: torch.Tensor, directions: torch.Tensor
    ) -> torch.Tensor:
        """Return per-(ray, primitive) RGB ``(R, N, 3)``."""
        n = int(features.shape[0])
        if features.shape[1] != self.feature_dim:
            raise ValueError(
                f"features have width {features.shape[1]}, mode {self.mode} needs {self.feature_dim}"
            )
        basis = sh_basis(directions, self.sh_degree)                    # (R, K)
        coeffs = features.reshape(n, self.basis_size, 3)                # (N, K, 3)
        # (R, K) x (N, K, 3) -> (R, N, 3)
        colors = torch.einsum("rk,nkc->rnc", basis, coeffs)
        return colors

    def view_consistency(self, features: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
        """Variance of the predicted colour across the given viewing directions."""
        colors = self.evaluate(features, directions)
        if colors.shape[0] < 2:
            return torch.zeros((), dtype=colors.dtype, device=colors.device)
        return colors.var(dim=0, unbiased=False).mean()


def color_matrix_from_scene(
    scene, branch: AppearanceBranch, features: np.ndarray, directions: torch.Tensor
) -> torch.Tensor:
    """Convenience: build the (R, N, 3) colour matrix for a numpy feature array."""
    feat = torch.as_tensor(features, dtype=directions.dtype, device=directions.device)
    return branch.evaluate(feat, directions)


__all__ = ["Y0", "SH_MODES", "sh_basis", "AppearanceBranch", "color_matrix_from_scene"]
