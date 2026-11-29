"""
Real-vs-generated metrics, computed by `ECGEN-Eval <https://vajira.info/ECGEN-Eval/>`_.

ECGEN does not implement distribution, fidelity, spectral, rhythm or privacy
metrics itself: :func:`evaluate` runs the metrics registered in the
``ecgen-eval`` package (``ecgen_eval.AVAILABLE_METRICS``) and can write its
interactive HTML report. What stays in :mod:`ecgen.evaluation` are the checks
that need the model's conditions or lead layout (condition / label adherence,
TSTR, masked reconstruction, lead consistency).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ecgen.evaluation.measure import ArrayLike, _as_numpy

# ECGEN-Eval's curated default: one or two metrics per evaluation question.
DEFAULT_METRICS = (
    "fd",
    "mmd",
    "pr_dist",
    "c2st",
    "rmse",
    "pearson",
    "dtw",
    "js_div",
    "psd",
    "heart_rate",
    "hrv",
    "nn_dist",
)


def _registry() -> Dict[str, Any]:
    try:
        from ecgen_eval import AVAILABLE_METRICS
    except ImportError as e:  # pragma: no cover - ecgen-eval is a dependency
        raise ImportError(
            "ecgen.evaluation.evaluate needs the ECGEN-Eval package: "
            "pip install ecgen-eval"
        ) from e
    return AVAILABLE_METRICS


def available_metrics() -> List[str]:
    """Metric keys that :func:`evaluate` accepts (those of ``ecgen-eval list-metrics``)."""
    return sorted(_registry())


def resolve_metrics(metrics: Optional[Sequence[str]] = None) -> List[str]:
    """
    Expand a metric selection: ``None`` is :data:`DEFAULT_METRICS`, ``"all"``
    is every metric except ``fed`` (which downloads a foundation model and
    needs ``ecgen-eval[fed]``, so it has to be named explicitly).
    """
    registry = _registry()
    if isinstance(metrics, str):
        metrics = [metrics]
    out: List[str] = []
    for key in metrics or DEFAULT_METRICS:
        key = key.lower()
        keys = [k for k in registry if k != "fed"] if key == "all" else [key]
        for k in keys:
            if k not in registry:
                raise ValueError(
                    f"Unknown metric '{k}'. Available: {', '.join(sorted(registry))}"
                )
            if k not in out:
                out.append(k)
    return out


def _lead_names(n_leads: int, lead_names: Optional[Sequence[str]]) -> List[str]:
    if lead_names is not None:
        if len(lead_names) != n_leads:
            raise ValueError(
                f"{len(lead_names)} lead names given for {n_leads}-lead ECGs"
            )
        return list(lead_names)
    from ecgen_eval.data.dataset import LEADS_8, LEADS_12

    return {12: list(LEADS_12), 8: list(LEADS_8)}.get(
        n_leads, [f"L{i + 1}" for i in range(n_leads)]
    )


def evaluate(
    real: ArrayLike,
    fake: ArrayLike,
    metrics: Optional[Sequence[str]] = None,
    *,
    fs: float = 500.0,
    lead_names: Optional[Sequence[str]] = None,
    pairing: str = "nn",
    metric_params: Optional[Dict[str, Dict[str, Any]]] = None,
    report: Optional[Union[str, Path]] = None,
    real_label: str = "real",
    fake_label: str = "generated",
) -> Dict[str, Any]:
    """
    Compare generated ECGs with real ones using ECGEN-Eval.

    Args:
        real: Real ECGs, ``[N_real, C, T]`` (NumPy or torch).
        fake: Generated ECGs, ``[N_fake, C, T]``, same leads, length and units.
        metrics: ECGEN-Eval metric keys (see :func:`available_metrics`);
            ``None`` runs :data:`DEFAULT_METRICS`, ``"all"`` everything but ``fed``.
        fs: Sampling rate in Hz, passed to the metrics that need it.
        lead_names: Names of the ``C`` leads, in array order. Pass the dataset's
            ``lead_names`` — MIMIC-IV-ECG stores aVF before aVL.
        pairing: How waveform metrics (rmse, pearson, ...) match recordings:
            ``"nn"`` (nearest neighbour), ``"paired"`` (``real[i]`` with
            ``fake[i]``, e.g. reconstructions) or ``"mean"``.
        metric_params: Extra constructor arguments per metric key, e.g.
            ``{"fed": {"backbone": "ecgfounder", "device": "cuda"}}``.
        report: If given, also write ECGEN-Eval's HTML report to this path.
        real_label: Name of the real set in the report.
        fake_label: Name of the generated set in the report.

    Returns:
        ``{metric key: ecgen_eval MetricResult}`` (``score``,
        ``higher_is_better``, ``per_lead_scores``, ``extra``). Use
        :func:`summarize` for a JSON-friendly dict.
    """
    registry = _registry()
    r = _as_numpy(real).astype(np.float32)
    f = _as_numpy(fake).astype(np.float32)
    if r.ndim != 3 or f.ndim != 3:
        raise ValueError(f"Expected [N, C, T] arrays, got {r.shape} and {f.shape}")
    if r.shape[1:] != f.shape[1:]:
        raise ValueError(
            f"Shape mismatch: real {r.shape[1:]} vs generated {f.shape[1:]}"
        )
    if pairing == "paired" and len(r) != len(f):
        raise ValueError(
            f"pairing='paired' needs equally many ECGs, got {len(r)} and {len(f)}"
        )
    names = _lead_names(r.shape[1], lead_names)
    metric_params = metric_params or {}

    results: Dict[str, Any] = {}
    for key in resolve_metrics(metrics):
        cls = registry[key]
        accepted = inspect.signature(cls.__init__).parameters
        kwargs: Dict[str, Any] = {}
        if "fs" in accepted:
            kwargs["fs"] = fs
        if "pairing" in accepted:
            kwargs["pairing"] = pairing
        kwargs.update(metric_params.get(key, {}))
        results[key] = cls(**kwargs).compute(real=r, synth=f, lead_names=names)

    if report is not None:
        from ecgen_eval.data.dataset import ECGDataset
        from ecgen_eval.report.html_report import generate_report

        def dataset(x: np.ndarray, label: str) -> "ECGDataset":
            return ECGDataset(
                data=x,
                lead_names=names,
                fs=float(fs),
                source_path=Path("."),
                label=label,
            )

        report = Path(report)
        report.parent.mkdir(parents=True, exist_ok=True)
        generate_report(
            real=dataset(r, real_label),
            synthetics=[dataset(f, fake_label)],
            metric_results={k: {fake_label: v} for k, v in results.items()},
            output_path=report,
            fs=float(fs),
        )
    return results


def summarize(results: Dict[str, Any], per_lead: bool = False) -> Dict[str, dict]:
    """
    Reduce :func:`evaluate` results to plain Python types:
    ``{key: {"score", "higher_is_better", <scalar extras>, ["per_lead"]}}``.
    """
    out: Dict[str, dict] = {}
    for key, res in results.items():
        row: Dict[str, Any] = {
            "score": float(res.score),
            "higher_is_better": bool(res.higher_is_better),
        }
        for name, value in (res.extra or {}).items():
            if isinstance(value, (bool, str)):
                row[name] = value
            elif isinstance(value, (int, float, np.integer, np.floating)):
                row[name] = float(value)
        if per_lead and res.per_lead_scores:
            row["per_lead"] = {k: float(v) for k, v in res.per_lead_scores.items()}
        out[key] = row
    return out
