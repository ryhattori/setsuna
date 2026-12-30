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

## Quick start

```python
import numpy as np, setsuna
F, Fneu = np.load("F.npy"), np.load("Fneu.npy")   # fluorescence and neuropil, neurons x frames (e.g. from Suite2p)
dff = setsuna.dff_from_fluorescence(F, Fneu, fps=30.0)
out = setsuna.infer(dff, fps=30.0, indicator="jGCaMP8s", cell_type="pyramidal", tolerance_ms=10, smooth_ms=25)
out["rate_smooth"]   # smoothed sub-frame rate (spikes/s); bin times in out["t_smooth"]
out["spike_times"]   # spike times (s), one array per neuron
out["rate"]          # expected spikes per frame
```

or from the command line:

```
setsuna run --F F.npy --Fneu Fneu.npy --fps 30 --indicator jGCaMP8s --tolerance-ms 10 --smooth-ms 25 --out spikes.npz
```

**Which output to use**

* **Firing-rate analyses** (tuning, correlations, population activity): `rate_smooth`, from `infer(..., smooth_ms=25)`
* **Timing analyses** (latency, synchrony, timing within the frame): `spike_times`, with `tolerance_ms` set to the
  precision you need
* **Frame-by-frame analyses**: `rate`

## Install

    pip install git+https://github.com/ryhattori/setsuna.git

Requires Python >= 3.10 and PyTorch >= 2.2; install PyTorch with CUDA first for GPU inference (see the user guide).
The trained models (release v1.0.1, about 64 MB) are downloaded the first time you run SETSUNA; to install them
beforehand, run

    setsuna download-models

## How it works

![SETSUNA network](https://raw.githubusercontent.com/ryhattori/setsuna/main/docs/img/network.png)

*Top: the network. Bottom: one layer enlarged. All layers in both branches have the same design. Schematic.*

The network reads a window of dF/F, one sample per frame, together with the recording's frame rate, noise level,
indicator and cell type and the time of each frame. Two branches of the same design, with separately learned weights,
pass it through four layers. Each layer has three blocks: a convolution over 15 neighboring frames, which sees the rise
and decay of single transients; self-attention among the frames within 20 s of recording, limited to 32-384 frames, which sees
the baseline and the neighboring events; and a feed-forward network. Each branch ends in two heads that return, for each
of 512 sub-bins per frame, the expected number of spikes and where within the frame they fall, and a gate set by the
noise level and frame rate mixes the two branches' outputs. The rate, and the spike times at the timing tolerance of the
analysis, are decoded from these outputs.

## Documentation

[docs/USER_GUIDE.md](https://github.com/ryhattori/setsuna/blob/main/docs/USER_GUIDE.md): installing, a demo notebook on a recording with electrophysiology (`examples/demo.ipynb`),
preparing input, choosing the indicator, cell type and timing tolerance, rates-only and sub-frame outputs, and
reading the output.

## Citation

Hattori, R. Breaking the frame-rate limit of calcium imaging. *bioRxiv* (2026).
[https://doi.org/10.64898/2026.12.12.773576](https://doi.org/10.64898/2026.12.12.773576)

## License

Copyright (C) 2026 Ryoma Hattori.

SETSUNA, including its trained models, is free software: you can redistribute it and/or modify it under the terms of the GNU General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](https://github.com/ryhattori/setsuna/blob/main/LICENSE) for the full text.
