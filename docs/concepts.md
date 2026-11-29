# Concepts

ECGEN trains every generative model through one runner (`ecgen train`) by
splitting a model into independent, swappable parts. Each part talks to the
others only through a small contract, so a new method, network, condition, or
dataset is one new class — not a new training script.

## The main flow

One YAML file describes a run. The runner builds the parts from registries,
trains the family, and writes a checkpoint that carries everything needed to
sample from it later; generated ECGs are then compared with real ones.

<figure class="arch">
<svg viewBox="0 0 760 748" role="img" aria-label="ECGEN main flow: configuration, runner, data, family, checkpoint, sampling and evaluation">
<text x="10" y="34" class="lg">1 · Configure</text>
<g data-info="<b>Config</b> — sections <code>experiment</code>, <code>model</code>, <code>data</code>, <code>checkpoint</code>, <code>callbacks</code>, <code>trainer</code>, <code>wandb</code>, <code>resume</code>. Command-line <code>dotted.key=value</code> overrides are applied after the YAML, so they win."><rect x="250" y="10" width="260" height="40" rx="6" class="plain"/><text x="380" y="27" class="c">experiment YAML</text><text x="380" y="42" class="xs c muted">configs/experiments/*.yaml + key=value overrides</text></g>
<path d="M380,52 L380,76" class="edge flow"/>
<text x="10" y="102" class="lg">2 · Build</text>
<g data-info="<b>Runner</b> (<code>ecgen.training.runner</code>) — builds the dataset, family and callbacks from <code>name</code> (registry) or <code>target</code> (import path), calls <code>model.set_data_info(...)</code>, and refuses configs whose channels, length, condition fields or slots do not fit."><rect x="150" y="78" width="460" height="42" rx="6" class="plain"/><text x="380" y="96" class="c">Runner — ecgen train</text><text x="380" y="111" class="xs c muted">builds every part by registry name or import path · checks they fit · creates the run directory</text></g>
<path d="M190,122 L130,154" class="edge flow"/><text x="118" y="140" class="xs r mono muted">DATASETS · MASKS</text>
<path d="M380,122 L380,226" class="edge flow"/><text x="388" y="178" class="xs mono muted">FAMILIES</text>
<path d="M570,122 L630,154" class="edge flow"/><text x="642" y="140" class="xs mono muted">CALLBACKS</text>
<g data-info="<b>Dataset</b> — returns dict samples <code>{signal [C,T], cond, cond_missing, meta}</code> and exposes <code>lead_names</code>, <code>fs</code>, <code>seq_length</code>. <b>Masks</b> (<code>data.masks</code>) mark which part of an ECG is observed for partial-ECG tasks."><rect x="30" y="156" width="200" height="44" rx="6" class="tensor"/><text x="130" y="175" class="c">Dataset + Masks</text><text x="130" y="190" class="xs c muted">mimic_iv_ecg · ptbxl · synthetic</text></g>
<g data-info="<b>Callbacks</b> — Lightning callbacks from the <code>CALLBACKS</code> registry: <code>generated_samples</code>, <code>ecg_visualization</code>, <code>vae_visualization</code>, <code>early_stopping</code>, <code>lr_monitor</code>, <code>model_checkpoint</code>."><rect x="530" y="156" width="200" height="44" rx="6" class="plain"/><text x="630" y="175" class="c">Callbacks</text><text x="630" y="190" class="xs c muted">sample plots · early stopping · LR monitor</text></g>
<text x="10" y="232" class="lg">3 · Train</text>
<path d="M130,202 L130,254" class="edge flow"/><text x="138" y="232" class="xs muted">ECGDataModule</text>
<g data-info="<b>ECGBatch</b> — what <code>ECGDataModule</code> collates: <code>signal</code>, <code>lead_names</code>, <code>fs</code>, <code>cond</code>, <code>cond_missing</code>, <code>obs_mask</code>, <code>meta</code>. Families read it with <code>self.get_signal(batch)</code> and <code>self.condition(batch)</code>."><rect x="30" y="256" width="200" height="44" rx="6" class="tensor"/><text x="130" y="275" class="c">ECGBatch</text><text x="130" y="290" class="xs c muted">signal [B,C,T] · cond · obs_mask</text></g>
<path d="M232,278 L268,278" class="edge flow"/>
<g data-info="<b>Family</b> — a <code>GenerativeModule</code> registered in <code>FAMILIES</code>. It owns the training objective, its optimizers and <code>sample()</code>: <code>vae</code>, <code>vqvae</code>, <code>vqvae_prior</code>, <code>pulse2pulse</code>, <code>diffusion</code>, <code>flow_matching</code>, <code>latent_diffusion</code>, <code>latent_flow_matching</code>."><rect x="270" y="228" width="470" height="176" rx="8" class="plain" stroke-dasharray="5 4"/><text x="284" y="248" class="sm">Family = GenerativeModule</text></g>
<g data-info="<b>Conditioner</b> — one encoder per condition field (<code>categorical</code>, <code>multilabel</code>, <code>numeric</code>, <code>fourier</code>, <code>masked_signal</code>, <code>text_hash</code>, <code>text</code>) combined into a <code>ConditionOutput(vector, tokens, dense)</code>, with per-field dropout and learned null embeddings for classifier-free guidance."><rect x="288" y="258" width="190" height="42" rx="6" class="module"/><text x="383" y="276" class="c">Conditioner</text><text x="383" y="291" class="xs c muted">field encoders → vector · tokens · dense</text></g>
<path d="M480,279 L530,279" class="edge flow"/>
<g data-info="<b>training_step</b> — each family computes its own loss (ELBO, VQ loss, WGAN-GP, cross-entropy, noise / velocity regression) and steps its own optimizers. Continuous families also keep EMA weights."><rect x="532" y="258" width="190" height="42" rx="6" class="loss"/><text x="627" y="276" class="c">training_step</text><text x="627" y="291" class="xs c muted">loss · optimizers · EMA</text></g>
<g data-info="<b>Process</b> (continuous families only) — corrupts clean ECGs for training (<code>training_pair</code>) and integrates back at sampling time (<code>sample</code>). A new diffusion or flow method is a new process, not a new family."><rect x="288" y="330" width="190" height="42" rx="6" class="module"/><text x="383" y="348" class="c">Process</text><text x="383" y="363" class="xs c muted">ddpm · rectified_flow</text></g>
<path d="M480,351 L530,351" class="edge flow"/><text x="505" y="340" class="xs c mono muted">x_t, t</text>
<g data-info="<b>Backbone</b> (continuous families only) — the network <code>forward(x, t, cond)</code>. It declares which condition slots it <code>accepts</code>."><rect x="532" y="330" width="190" height="42" rx="6" class="module"/><text x="627" y="348" class="c">Backbone</text><text x="627" y="363" class="xs c muted">unet1d · dit1d · ssm · mamba</text></g>
<path d="M627,328 L627,304" class="edge flow"/>
<text x="505" y="394" class="xs c muted">vae · vqvae (+ prior) · pulse2pulse bring their own networks; diffusion / flow matching = process + backbone</text>
<path d="M380,406 L380,446" class="edge flow"/><text x="388" y="430" class="xs mono muted">pl.Trainer.fit</text>
<g data-info="<b>Checkpoint</b> — <code>checkpoints/last.ckpt</code> plus per-epoch files. Besides the weights it stores the flat config, <code>ecgen_family</code>, <code>ecgen_data_info</code> (lead names, fs, length, scaling, normalizers), EMA weights, and the frozen stage-1 model for two-stage families. Nothing else is needed to sample."><rect x="270" y="448" width="220" height="44" rx="6" class="tensor"/><text x="380" y="467" class="c">Checkpoint</text><text x="380" y="482" class="xs c muted">weights · config · family · data info</text></g>
<path d="M268,470 L234,470" class="edge flow"/>
<g data-info="<b>Run directory</b> — <code>checkpoints/</code>, <code>samples/</code>, <code>metrics/train_val_metrics.json</code>, <code>tb/</code>, <code>config_resolved.yaml</code>, <code>metadata.json</code>."><rect x="30" y="448" width="200" height="44" rx="6" class="plain"/><text x="130" y="467" class="c">Run directory</text><text x="130" y="482" class="xs c muted">runs/&lt;name&gt;/seed_&lt;seed&gt;/</text></g>
<text x="10" y="536" class="lg">4 · Sample</text>
<path d="M380,494 L380,546" class="edge flow"/>
<g data-info="<b>Sampling inputs</b> — <code>cond={field: value}</code> in raw units (the checkpoint carries the normalizers), <code>obs</code> + <code>obs_mask</code> for inpainting / lead reconstruction, <code>guidance</code> for classifier-free guidance, <code>steps</code> for diffusion and flow."><rect x="30" y="548" width="200" height="44" rx="6" class="tensor"/><text x="130" y="567" class="c">conditions</text><text x="130" y="582" class="xs c muted">cond (raw units) · obs · guidance</text></g>
<path d="M232,570 L268,570" class="edge flow"/>
<g data-info="<b>Sampling</b> — <code>ecgen sample &lt;ckpt&gt; -n 16 -o out/</code> or <code>ecgen.sample(...)</code> loads the right family from the checkpoint and calls its <code>sample()</code>. Output as <code>npy</code>, <code>csv</code> or <code>wfdb</code>, optionally completed to 12 leads and plotted."><rect x="270" y="548" width="220" height="44" rx="6" class="module"/><text x="380" y="567" class="c">ecgen sample</text><text x="380" y="582" class="xs c muted">ecgen.sample(ckpt, n, cond=…)</text></g>
<path d="M492,570 L522,570" class="edge flow"/>
<path data-ecg="528,546,170,46" data-lead="II" data-seed="5" data-beats="3" class="trace fake"/>
<text x="528" y="606" class="xs muted">generated ECGs [N, C, T] (schematic)</text>
<text x="10" y="640" class="lg">5 · Evaluate</text>
<path d="M704,570 L724,570 L724,674 L494,674" class="edge flow"/>
<g data-info="<b>Real ECGs</b> — <code>ecgen evaluate</code> loads them from the dataset in the experiment YAML, with the same leads, scaling and sampling rate as training."><rect x="30" y="652" width="200" height="44" rx="6" class="tensor"/><text x="130" y="671" class="c">real ECGs</text><text x="130" y="686" class="xs c muted">test split of the same dataset</text></g>
<path d="M232,674 L268,674" class="edge flow"/>
<g data-info="<b>Evaluation</b> — <code>ecgen evaluate samples.npy config.yaml</code> / <code>ecgen.evaluation.evaluate</code> run ECGEN-Eval metrics (Fréchet distance, MMD, precision / recall, fidelity, PSD, heart rate, nearest-neighbour distance, ...). Condition adherence, TSTR and lead-consistency checks live in <code>ecgen.evaluation</code>."><rect x="270" y="652" width="220" height="44" rx="6" class="ok"/><text x="380" y="671" class="c">ecgen evaluate</text><text x="380" y="686" class="xs c muted">ECGEN-Eval metrics</text></g>
<path d="M380,698 L380,716" class="edge flow"/>
<text x="380" y="734" class="sm c">JSON scores · interactive HTML report</text>
</svg>
<div class="arch-info">Hover over (or tap) a block for details.</div>
</figure>

```bash
ecgen train configs/experiments/diffusion_mimic.yaml            # 1–3
ecgen sample runs/.../checkpoints/last.ckpt -n 256 -o gen/ --format npy   # 4
ecgen evaluate gen/samples.npy configs/experiments/diffusion_mimic.yaml  # 5
```

## The parts

| Part | Owns | Contract | Registry | Built-ins |
|---|---|---|---|---|
| **Dataset** | Reading records, splits, condition fields, normalizers | Dict samples `{signal [C,T], cond, cond_missing, meta}` + `lead_names`, `fs`, `seq_length`, `field_normalizers` | `DATASETS` | `mimic_iv_ecg`, `ptbxl`, `synthetic` |
| **Masks** | Which part of an ECG is observed (partial-ECG tasks) | `obs_mask [C,T]`, 1 = observed | `MASKS` | `lead_subset`, `time_span`, `forecast`, `random_points`, `none`, `unobserved`, `mixture` |
| **Batch** | Collation | `ECGBatch(signal, lead_names, fs, cond, cond_missing, obs_mask, meta)` | — | `ECGDataModule` |
| **Condition encoders** | One field → one slot | `vector [B,D]`, `tokens [B,N,D]` + mask, or `dense [B,C',T]` | `CONDITION_ENCODERS` | `categorical`, `multilabel`, `numeric`, `fourier`, `masked_signal`, `text_hash`, `text` |
| **Conditioner** | Combining fields, dropout, null embeddings | `ConditionOutput(vector, tokens, tokens_mask, dense)` | — | `CompositeConditioner` |
| **Family** | The training objective and sampler | `GenerativeModule`: `__init__(config=None, **kw)`, `training_step`, `sample(n, cond=, obs=, …)`, `supports`, `accepts` | `FAMILIES` | `vae`, `vqvae`, `vqvae_prior`, `pulse2pulse`, `diffusion`, `flow_matching`, `latent_diffusion`, `latent_flow_matching` |
| **Process** | (continuous families) corruption + integration | `training_pair(x0, noise)`, `sample(model_fn, shape, steps, …)` | `PROCESSES` | `ddpm`, `rectified_flow` |
| **Backbone** | (continuous families) the network | `forward(x, t, cond)`, `accepts` | `BACKBONES` | `unet1d`, `dit1d`, `ssm`, `mamba` |
| **Callbacks** | Plots, early stopping, … | Lightning callbacks | `CALLBACKS` | `vae_visualization`, `ecg_visualization`, `generated_samples`, `early_stopping`, `lr_monitor`, `model_checkpoint` |
| **Runner** | Run dirs, loggers, checkpoints, compatibility checks | YAML config → `pl.Trainer.fit` | — | `ecgen train` |

Every registry also accepts `target: package.module.Class`, so code outside the
library plugs in without registration.

## What travels with a checkpoint

- the family's config (flat hyperparameters → `Family.load_from_checkpoint(path)` works);
- `ecgen_family`: the registry name, so `ecgen.sample(path)` needs nothing else;
- `ecgen_data_info`: lead names, sampling rate, length, scaling, and one normalizer per
  numeric condition field, so `sample(cond={...})` takes raw units;
- the `ECGDataModule` state, and EMA weights for continuous families;
- for two-stage models (PixelCNN prior, latent diffusion/flow) the frozen stage-1 config
  and weights, so stage 1 is not needed again.

## Checks before training

The runner refuses a config when the model's channel count or fixed length
disagrees with the dataset, a family that cannot be conditioned gets a
`conditioning` block, an encoder produces a slot the family or backbone cannot
consume, a condition field is not in the data, or an observation encoder is
configured without `data.masks`.

## Where to go next

- [Training with `ecgen train`](training/runner.md)
- [Conditioning](training/conditioning.md)
- [Sampling](training/sampling.md)
- [Diffusion & flow matching](models/diffusion.md)
- [Extending ECGEN](extending.md)
