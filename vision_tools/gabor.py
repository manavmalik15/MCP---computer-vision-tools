from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def gabor_texture_features(rgb: np.ndarray) -> dict[str, Any]:
    """
    Compute lightweight Gabor texture statistics.

    Returns aggregate stats (mean/std/energy) across a bank of filters.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float32) / 255.0

    thetas = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    sigmas = [2.0, 4.0]
    lambdas = [4.0, 8.0]
    gamma = 0.5

    energies: list[float] = []
    means: list[float] = []
    stds: list[float] = []

    for theta in thetas:
        for sigma in sigmas:
            for lam in lambdas:
                ksize = int(6 * sigma + 1) | 1
                kernel = cv2.getGaborKernel(
                    (ksize, ksize),
                    sigma=sigma,
                    theta=theta,
                    lambd=lam,
                    gamma=gamma,
                    psi=0,
                    ktype=cv2.CV_32F,
                )
                resp = cv2.filter2D(gray, cv2.CV_32F, kernel)
                means.append(float(resp.mean()))
                stds.append(float(resp.std()))
                energies.append(float(np.mean(resp * resp)))

    return {
        "n_filters": len(energies),
        "energy_mean": float(np.mean(energies)),
        "energy_std": float(np.std(energies)),
        "resp_mean_mean": float(np.mean(means)),
        "resp_std_mean": float(np.mean(stds)),
    }

