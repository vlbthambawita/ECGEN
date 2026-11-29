"""
Checks that depend on ECGEN's lead layout, masks or data splits: lead
consistency, masked (partial-ECG) reconstruction, and memorisation against the
training set. Arrays are ``[N, C, T]`` (NumPy or torch).

Real-vs-generated distribution, fidelity, spectral and rhythm metrics come from
ECGEN-Eval, see :func:`ecgen.evaluation.evaluate`.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from ecgen.evaluation.measure import ArrayLike, _as_numpy

# ------------------------------------------------------- lead consistency


def inter_lead_correlation_error(real: ArrayLike, fake: ArrayLike) -> float:
    """Mean |corr_real − corr_fake| over lead pairs, using mean correlation matrices (MIDT-ECG)."""

    def mean_corr(x: np.ndarray) -> np.ndarray:
        return np.nanmean(np.stack([np.corrcoef(e) for e in x]), axis=0)

    r, f = mean_corr(_as_numpy(real)), mean_corr(_as_numpy(fake))
    iu = np.triu_indices(r.shape[0], k=1)
    return float(np.abs(r[iu] - f[iu]).mean())


def einthoven_residual(x: ArrayLike, lead_names: Sequence[str]) -> Dict[str, float]:
    """
    Relative residuals of the limb-lead identities (III = II − I,
    aVR = −(I + II)/2, aVL = I − II/2, aVF = II − I/2) after per-lead centering;
    ~0 for real recordings, larger when a model generates all 12 leads independently.
    """
    x = _as_numpy(x)
    x = x - x.mean(-1, keepdims=True)
    idx = {n: i for i, n in enumerate(lead_names)}
    need = ("I", "II", "III", "aVR", "aVL", "aVF")
    if not all(n in idx for n in need):
        raise ValueError(
            f"einthoven_residual needs leads {need}; got {list(lead_names)}"
        )
    i, ii = x[:, idx["I"]], x[:, idx["II"]]
    expected = {
        "III": ii - i,
        "aVR": -(i + ii) / 2,
        "aVL": i - ii / 2,
        "aVF": ii - i / 2,
    }
    out = {}
    for name, exp in expected.items():
        actual = x[:, idx[name]]
        out[name] = float(
            np.linalg.norm(actual - exp) / (np.linalg.norm(actual) + 1e-12)
        )
    out["mean"] = float(np.mean(list(out.values())))
    return out


# ------------------------------------------------------- reconstruction


def reconstruction_metrics(
    pred: ArrayLike, true: ArrayLike, unobserved: ArrayLike
) -> Dict[str, float]:
    """
    MAE, RMSE and mean Pearson r on the unobserved entries (``unobserved``:
    ``[N, C, T]`` or ``[C]`` / ``[N, C]`` bool, True = to evaluate).
    """
    p, t = _as_numpy(pred), _as_numpy(true)
    m = np.asarray(_as_numpy(unobserved), dtype=bool)
    if m.ndim == 1:
        m = np.broadcast_to(m[None, :, None], p.shape)
    elif m.ndim == 2:
        m = np.broadcast_to(m[:, :, None], p.shape)
    err = (p - t)[m]
    rs = []
    for n in range(p.shape[0]):
        for c in range(p.shape[1]):
            sel = m[n, c]
            if sel.sum() > 2 and p[n, c][sel].std() > 0 and t[n, c][sel].std() > 0:
                rs.append(np.corrcoef(p[n, c][sel], t[n, c][sel])[0, 1])
    return {
        "mae": float(np.abs(err).mean()) if err.size else float("nan"),
        "rmse": float(np.sqrt((err**2).mean())) if err.size else float("nan"),
        "pearson_r": float(np.mean(rs)) if rs else float("nan"),
    }


# --------------------------------------------------------- memorisation


def nearest_neighbour_distances(
    query: ArrayLike, reference: ArrayLike, batch: int = 256
) -> np.ndarray:
    """L2 distance from each query ECG to its nearest reference ECG (flattened signals)."""
    q = _as_numpy(query).reshape(len(_as_numpy(query)), -1)
    r = _as_numpy(reference).reshape(len(_as_numpy(reference)), -1)
    r2 = (r**2).sum(1)
    out = []
    for i in range(0, len(q), batch):
        qb = q[i : i + batch]
        d2 = (qb**2).sum(1)[:, None] + r2[None] - 2 * qb @ r.T
        out.append(np.sqrt(np.clip(d2.min(1), 0, None)))
    return np.concatenate(out)


def memorization_ratio(
    fake: ArrayLike, train: ArrayLike, real_holdout: ArrayLike
) -> Dict[str, float]:
    """
    Median nearest-neighbour distance of generated ECGs to the training set,
    divided by that of held-out real ECGs. Values well below 1 suggest copying.
    """
    d_fake = nearest_neighbour_distances(fake, train)
    d_real = nearest_neighbour_distances(real_holdout, train)
    return {
        "nn_fake_median": float(np.median(d_fake)),
        "nn_real_median": float(np.median(d_real)),
        "ratio": float(np.median(d_fake) / (np.median(d_real) + 1e-12)),
    }
