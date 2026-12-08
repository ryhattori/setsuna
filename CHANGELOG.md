# Changelog

## 1.0.1 (2026-12-08)

**New models (C169), release v1.0.1.** Every model family is retrained: the pyramidal specialists and generalist, the
interneuron models (named and unknown indicator), the spinal cord models and the all-cell-types models
(`setsuna_models_v1.0.1.zip`, 135 checkpoints, about 64 MB; downloaded on first use as before). The network and the
decoders are unchanged. What changed in training:

- **One dF/F convention.** All ground-truth recordings now use the same dF/F: the neuropil-corrected trace relative to
  its own baseline. One dataset (Wei et al. 2020) had been stored relative to the raw-fluorescence baseline and was
  rebuilt. Three of its recordings were left out because their baseline sat at the floor for about half the frames.
- **Less dependence on the size of dF/F.** The noise level the models are conditioned on was jittered during training,
  and a share of the training windows kept their native noise. Traces whose dF/F is a few times smaller or larger
  than the training data (for example from another dF/F convention) now give much smaller count errors than with the
  0.9 models.

**dF/F helper matches the training data.** `dff_from_fluorescence` now returns

    dF/F = (Fc - B_c) / max(B_c, 0.1 * B_raw),   Fc = F - neuropil_coefficient * Fneu

the neuropil-corrected trace over its own maximin baseline, floored at a tenth of the raw-fluorescence baseline, so a
dim cell beside bright neuropil cannot inflate dF/F without bound. The 0.9 helper divided by the raw baseline, which
gives dF/F about 2-3 times smaller for cytosolic GCaMP with typical neuropil. The new helper reproduces the dF/F of the
C169 training recordings. Both floors are relative, so any fluorescence units work. Frames whose baseline stays at
or below zero after the dark-level correction below have no defined dF/F and are returned as 0, with a warning.

**Dark-level correction, on by default.** When some neuron's raw-fluorescence baseline is at or below zero (the
recording's zero sits above the level of no light, e.g. a detector or digitizer offset), `dff_from_fluorescence`
estimates the dark level (the darkest 0.5% of the registered mean image, `mean_image=`, or else of the neurons' and
neuropil median traces), subtracts it from F and Fneu when it is below zero, and says so in a warning;
`return_info=True` returns the value subtracted. Recordings where every neuron's baseline is positive are not changed
(bit for bit). `dark_offset=<number>` sets the level yourself, `dark_offset=None` turns the correction off; the
command line has `--dark-offset` and `--mean-image`. JupiterScope applies the same correction, with the same result.

**Rates and counts from 1.0.1 are therefore not directly comparable with those from 0.9.x**: re-run the
whole dataset with one version.

**Other changes.**
- The noise-level guard (`NU_GUARD_K = 0.25`) is kept. With the C169 models it is no longer needed to prevent large
  over-counts: on recordings with electrophysiology whose dF/F was shrunk tenfold, the worst neuron over-counted 1.4-2.5
  times without it. It never engages at the training data's scale (outputs identical with and without it); on
  traces with dF/F 2-10 times too small it brings median counts back toward their values at the right scale and never
  lowers the median or minimum correlation.
- The photon-noise count calibration (`setsuna.photon_calibration`, applied by the caller to reported counts of the
  pyramidal models) is refitted for the C169 models: `photon_calibration_optA_isorel_c169_v1.json` replaces
  `photon_calibration_optA_isorel_v1.json`. Same procedure and photon benchmark rows as before; out of fold, the
  median count at 0.5 photons per frame goes from 4.0-10.4 times the true count to 1.4-2.6 times. JupiterScope uses
  the same table.
- `tools/package_models.py` writes the `.sha256` file with LF line endings, so `sha256sum -c` works on every system.

**Earlier releases stay available.** Version 0.9.1 (`pip install setsuna==0.9.1`) and its models (release v0.9.0,
`setsuna_models_v0.9.0.zip`) are unchanged and can still be installed, for example to reproduce earlier results. Each
version of the package downloads the models it was built with. A model folder can hold both sets: 1.0.1 loads only
the C169 files.

## 0.9.1 (2026-11-25)

Smoothed sub-frame rate (`smooth_ms`, `rate_smooth`, `smooth_rate`); models unchanged (release v0.9.0).

## 0.9.0 (2026-11-15)

First public release (models: release v0.9.0).
