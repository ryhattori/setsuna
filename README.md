<p align="center">
  <img src="https://raw.githubusercontent.com/ryhattori/setsuna/main/docs/banner.png" width="820"
       alt="SETSUNA - Spike Estimation with Temporal Super-resolution, Universal across Neuron types and Acquisition settings">
</p>

# SETSUNA

**Spike Estimation with Temporal Super-resolution, Universal across Neuron types and Acquisition settings.**

SETSUNA infers spikes from two-photon calcium imaging on a time grid 512 times finer than the imaging frame. One network
design, conditioned on frame rate, noise level, indicator and cell type, serves frame rates from 1 to 120 Hz and the noise
levels of real experiments, and generalizes across indicators and cell types, including those for which no simultaneous
electrophysiology was available in training.

![SETSUNA network](https://raw.githubusercontent.com/ryhattori/setsuna/main/docs/img/network.png)

The trace, with its frame rate, noise level, indicator and cell type as context, is processed by two branches of four
conformer-style layers (convolution over neighbouring frames, self-attention within about 20 s, feed-forward network), whose
outputs a gate mixes according to noise level and frame rate. A count head and a within-frame head return 512 sub-bins per
frame, from which the rate and spike times at the analysis's timing tolerance are decoded.

```python
import setsuna
dff = setsuna.dff_from_fluorescence(F, Fneu, fps=30.0)          # raw + neuropil fluorescence -> fractional dF/F
out = setsuna.infer(dff, fps=30.0, indicator="jGCaMP8s", tolerance_ms=10)
out["rate"]          # expected spikes per frame
# for firing-rate analyses: infer(..., smooth_ms=25) adds out["rate_smooth"], the sub-frame rate smoothed with a
# 25-ms Gaussian (spikes/s)
out["spike_times"]   # spike times (s), decoded at 10-ms precision
```

```
setsuna run --npz traces.npz --fps 30 --indicator jGCaMP8s --tolerance-ms 10 --out spikes.npz
```

## Install

    pip install git+https://github.com/ryhattori/setsuna.git

Requires Python >= 3.10 and PyTorch >= 2.2; install PyTorch with CUDA first for GPU inference (see the user guide).
The trained models (release v1.0.1, about 64 MB) are downloaded the first time you run SETSUNA; to install them
beforehand, run

    setsuna download-models

## Documentation

[docs/USER_GUIDE.md](https://github.com/ryhattori/setsuna/blob/main/docs/USER_GUIDE.md): installing, a demo notebook on a recording with electrophysiology (`examples/demo.ipynb`),
preparing input, choosing the indicator, cell type and timing tolerance, rates-only and sub-frame outputs, and
reading the output.

SETSUNA is also built into JupiterScope, which runs it from a GUI after registration, segmentation and fluorescence
extraction.

## Citation

Hattori, R. Breaking the frame-rate limit of calcium imaging. *bioRxiv* (2026).
[https://doi.org/10.64898/2026.12.12.773576](https://doi.org/10.64898/2026.12.12.773576)

```bibtex
@article{hattori2026setsuna,
  author  = {Hattori, Ryoma},
  title   = {Breaking the frame-rate limit of calcium imaging},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.12.773576},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.12.773576v1}
}
```

## Licence

Copyright (C) 2026 Ryoma Hattori.

SETSUNA, including its trained models, is free software: you can redistribute it and/or modify it under the terms of the GNU General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](https://github.com/ryhattori/setsuna/blob/main/LICENSE) for the full text.
