# Evaluation Metrics

ECGEN evaluates generated ECGs with **[ECGEN-Eval](https://vajira.info/ECGEN-Eval/)**
(`pip install ecgen-eval`, imported as `ecgen_eval`; installed with `ecgen`). ECGEN-Eval owns
the real-vs-generated metrics and the interactive HTML report; this repository keeps the
training losses (`ecgen.families.*.losses`, `ecgen.training.losses`) and a few checks that
need the model's conditions, masks or lead layout.

| Question | Where |
|---|---|
| Does the generated distribution match the real one? (`fd`, `fed`, `mmd`, `swd`, `pr_dist`, `js_div`, `ks_test`, `c2st`) | ECGEN-Eval via `ecgen.evaluation.evaluate` / `ecgen evaluate` |
| Waveform fidelity (`rmse`, `mse`, `mae`, `prd`, `psnr`, `ssim`, `pearson`, `cosine`, `euclidean`, `dtw`, `curve_frechet`) | ECGEN-Eval |
| Signal quality, spectrum, rhythm (`sqi`, `psd`, `spectral_entropy`, `heart_rate`, `hrv`) | ECGEN-Eval |
| Privacy / copying (`nn_dist`) | ECGEN-Eval |
| Does the model follow its conditions? (heart rate, labels, TSTR) | `ecgen.evaluation` (below) |
| Lead consistency, masked reconstruction, train-set memorisation | `ecgen.evaluation` (below) |

See the ECGEN-Eval documentation for what each metric measures and how to read it.

## Command line

```bash
ecgen sample runs/.../last.ckpt -n 256 -o gen/ --format npy
ecgen evaluate gen/samples.npy configs/experiments/diffusion_mimic.yaml --split test -n 256
ecgen evaluate gen/samples.npy <config.yaml> -m fd -m mmd -m fed --report report.html
```

`ecgen evaluate` loads `-n` real ECGs from the dataset in the experiment YAML (same leads,
scaling and sampling rate as training), runs the selected ECGEN-Eval metrics against the
generated array and prints JSON:

```json
{
  "metrics": {"fd": {"score": 1.93, "higher_is_better": false}, "...": {}},
  "inter_lead_correlation_error": 0.04,
  "n_real": 256,
  "n_generated": 256
}
```

| Option | Meaning |
|---|---|
| `-m KEY` (repeatable) | ECGEN-Eval metric key. Default: its curated set (`fd`, `mmd`, `pr_dist`, `c2st`, `rmse`, `pearson`, `dtw`, `js_div`, `psd`, `heart_rate`, `hrv`, `nn_dist`). `-m all` = every metric except `fed` |
| `--pairing nn\|paired\|mean` | How waveform metrics match recordings; use `paired` when `samples[i]` reconstructs real ECG `i` |
| `--report out.html` | Also write ECGEN-Eval's HTML report (waveform gallery, per-lead scores, beat morphology) |
| `--per-lead` | Include per-lead scores in the JSON |
| `--split`, `-n`, `--fs` | Real split, number of real ECGs, sampling rate override |

`fed` (Fréchet ECG Distance on foundation-model embeddings) downloads model weights and needs
`pip install "ecgen[fed]"`. Clinical features and neurokit2 R-peaks need `pip install "ecgen[eval]"`.

If you already have real ECGs as files (`.npy`, WFDB, CSV), ECGEN-Eval's own CLI works on the
output of `ecgen sample` directly, and compares several models in one report:

```bash
ecgen-eval eval --real real.npy --synthetic gen_a/samples.npy --synthetic gen_b/samples.npy -o report.html
```

## Python

```python
from ecgen.evaluation import evaluate, summarize

results = evaluate(
    real, fake,                      # [N, C, T] NumPy arrays or tensors, same units
    metrics=["fd", "mmd", "pr_dist"],  # None = default set, "all" = all but fed
    fs=500, lead_names=ds.lead_names,
    report="report.html",            # optional
)
results["fd"].score, results["fd"].per_lead_scores   # ecgen_eval MetricResult
summarize(results)                                    # JSON-friendly dict
```

`evaluate` passes `fs` and `pairing` to the metrics that take them; other constructor
arguments go through `metric_params`, e.g.
`metric_params={"fed": {"backbone": "ecgfounder", "device": "cuda"}}`.

!!! note "Lead order"
    Pass the dataset's `lead_names`. MIMIC-IV-ECG stores aVF before aVL, so the default
    12-lead naming would mislabel those two leads in per-lead scores and the report.

## Condition- and lead-specific checks (`ecgen.evaluation`)

These need information ECGEN-Eval does not see (the requested condition, the observation
mask, the training split). They take `[N, C, T]` arrays or tensors.

| Function | What it measures |
|---|---|
| `heart_rate(x, fs, method="simple" \| "neurokit")`, `adherence(requested, measured)` | Requested vs. measured heart rate (MAE, Pearson r) — condition adherence for measurement conditioning |
| `fit_classifier`, `label_adherence`, `tstr` | A small 1D-ResNet: train it on real labelled ECGs (separate from the generator's training data), then score generated ECGs against the labels they were generated for (macro AUROC), or train on synthetic and test on real (TSTR) |
| `reconstruction_metrics(pred, true, unobserved)` | MAE, RMSE, Pearson r on the unobserved part (lead reconstruction, imputation) |
| `inter_lead_correlation_error(real, fake)` | Mean absolute difference of the average lead-correlation matrices (MIDT-ECG) |
| `einthoven_residual(x, lead_names)` | Relative violation of III = II − I, aVR, aVL, aVF identities (≈0 for real 12-lead ECGs) |
| `memorization_ratio(fake, train, real_holdout)` | Nearest-neighbour distance of generated ECGs to the training set relative to held-out real ECGs (≪ 1 suggests copying) |

```bash
python scripts/evaluate/condition_adherence.py <ckpt> --family diffusion --target rr_interval
python scripts/evaluate/lead_reconstruction.py <ckpt> --family diffusion --keep I
```

!!! info "Removed in favour of ECGEN-Eval"
    `ecgen.evaluation.distribution_metrics`, `frechet_distance`, `mmd_rbf`,
    `precision_recall`, `handcrafted_features` and `module_features`, and the research-layout
    `evaluation/metrics/` (signal quality, diversity, FID) and `evaluation/visualize.py`, were
    removed. Use `evaluate(real, fake, ["fd", "mmd", "pr_dist"])`, `sqi`, and the HTML report.
    Scores are not comparable with the old ones: ECGEN-Eval uses its own feature spaces.

## Benchmarking (`evaluation/benchmark.py`)

`ModelBenchmark` measures size and speed for any `nn.Module` whose `forward` accepts a single
`torch.randn(input_shape)` tensor.

```python
ModelBenchmark(model, device: str = "cuda")
```

| Method | What it records in `self.results` |
|--------|-----------------------------------|
| `count_parameters()` | `total_parameters`, `trainable_parameters`, `total_parameters_millions` |
| `measure_inference_time(input_shape, n_runs=100, warmup=10)` | `inference_time_ms` (mean per forward), `throughput_samples_per_sec` (`input_shape[0]` / mean time) |
| `measure_memory_usage(input_shape)` | `memory_allocated_mb`, `memory_reserved_mb` (peak); no-op unless `device == "cuda"` |
| `run_full_benchmark(input_shape, save_path=None)` | Runs all of the above, optionally writes JSON to `save_path`, returns `results` |
| `print_results()` | Pretty-prints `results` |

```python
from evaluation.benchmark import ModelBenchmark
from ecgen.families.gan.pulse2pulse import Pulse2PulseGAN, Pulse2PulseConfig

model = Pulse2PulseGAN(Pulse2PulseConfig()).netG.to("cuda")   # move it yourself
bench = ModelBenchmark(model, device="cuda")
bench.run_full_benchmark(input_shape=(32, 8, 5000), save_path="benchmark_results.json")
bench.print_results()
```

!!! note
    `ModelBenchmark` does **not** move the model to `device`; it only moves the dummy input.
    CUDA synchronisation and memory measurement only happen when `device` is exactly the
    string `"cuda"`, so `"cuda:1"` skips both.

## Evaluation scripts (`scripts/evaluate/`)

!!! warning "Placeholders"
    Both scripts only parse their arguments and print a "to be implemented" message. They do
    not load checkpoints or compute any metrics yet. Use `ecgen evaluate` or the Python API above instead.

| Script | Flags | Current behaviour |
|--------|-------|-------------------|
| `evaluate_model.py` | `--checkpoint` (required), `--data_dir` (required), `--output_dir` (default `evaluation_results`) | Prints `Model evaluation - to be implemented` |
| `benchmark_models.py` | `--checkpoints` (required, one or more), `--data_dir` (required), `--output_dir` (default `benchmark_results`) | Prints `Model benchmarking - to be implemented` |

```bash
python scripts/evaluate/evaluate_model.py --checkpoint path/to/model.ckpt --data_dir /path/to/data
python scripts/evaluate/benchmark_models.py --checkpoints a.ckpt b.ckpt --data_dir /path/to/data
```

These scripts use underscore flags (`--data_dir`), while the training scripts use hyphens
(`--data-dir`). Each script adds the repo root to `sys.path`, so they run from any working
directory.

## Training-time metrics (`training/metrics/`)

These are torch functions that return tensors, intended for use inside training/validation
steps. `training/metrics/__init__.py` re-exports nothing, so import from the submodules.

| Module | Function | Description |
|--------|----------|-------------|
| `training.metrics.reconstruction` | `reconstruction_mse(pred, target) -> Tensor` | `mean((pred - target)²)` |
| `training.metrics.reconstruction` | `reconstruction_mae(pred, target) -> Tensor` | `mean(|pred - target|)` |
| `training.metrics.generation` | `signal_to_noise_ratio(signal, noise) -> Tensor` | `10·log10(mean(signal²) / (mean(noise²) + 1e-8))`, given an explicit noise tensor |
| `training.metrics.clinical` | `wasserstein_distance(d_real, d_fake) -> Tensor` | `d_real.mean() - d_fake.mean()`, the WGAN critic estimate (higher means the critic separates real from fake better) |
| `training.metrics.clinical` | `gradient_penalty_loss(discriminator, real_data, fake_data, lmbda=10.0) -> Tensor` | WGAN-GP penalty on random interpolates of `(B, C, L)` tensors; same as `calc_gradient_penalty` in the [Pulse2Pulse GAN](../models/gan.md#training-objective-wgan-gp) |

!!! note
    Despite its name, `training/metrics/clinical.py` contains only GAN critic metrics, not
    clinical ones such as intervals or heart rate. For signal quality, intervals and heart
    rate of generated ECGs use ECGEN-Eval (`sqi`, `heart_rate`, `hrv`, `ecgen-eval features`).

None of the current Lightning modules import `training.metrics`. `Pulse2PulseGAN` computes
its Wasserstein estimate and gradient penalty inline.

## See also

- API reference: [Evaluation](../api/evaluation.md), [Training](../api/training.md)
- [Pulse2Pulse GAN](../models/gan.md), [VAE](../models/vae.md)
- [Visualization](../visualization/guide.md)
