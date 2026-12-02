# Third-party notices — CP7-B.3

## MK-UNet source

- Source: https://github.com/SLDGroup/MK-UNet.git
- Restored upstream commit: `2fa8b230a057602539af7655203ad434bf56a5b6`.
- Copyright (c) 2025, System Level Design Group.
- License: BSD 3-Clause; the complete original notice, conditions and disclaimer
  are retained in [licenses/MK-UNet-LICENSE](licenses/MK-UNet-LICENSE).
- Reuse scope: `mkunet_network.py` copied byte-for-byte to
  `src/mkunet_network.py`, including the unmodified `MK_UNet` architecture.
  No other upstream implementation or nested Git repository is imported.

The restored commit identifies the local source used for this import. It is
**not a verified training commit**: the Colab runtime is gone and the exported
configuration did not record the training source commit. Successful strict
checkpoint loading demonstrates compatibility, not historical commit identity.

## Experiment artifacts and public-distribution blocker

The user reports training MK-UNet on ISIC2018 for 20 epochs on a Colab Tesla T4.
Selected artifacts are copied without content changes from the local
`/mnt/d/AI20K/day18_export` export. The exported checkpoint is renamed to
`models/final.pt`; configuration remains `models/config.json`. Logs, metrics,
aggregate plots and benchmark exports are retained under `docs/`.
`docs/test-metrics.txt` reproduces the exported test JSON without rounding;
these results are not a new local test-set evaluation. Exported AMP/GPU settings
and benchmark results describe their original runtime, not CPU FP32 inference.

The BSD source license does not establish rights to redistribute the ISIC2018
dataset, its images, or trained weights. Applicable dataset terms and permission
to distribute these weights have not been verified in this checkpoint. This is
a **blocker before public distribution**; local import is not publication approval.
No claim is made here about the applicable dataset license or weight ownership.

`best_cases.png`, `worst_cases.png` and `severe_failure_cases.png` are intentionally
excluded pending verification of permission to publish ISIC2018 images. No dataset,
ZIP archive or virtual environment is imported. Existing local environments remain
outside the submission through `.gitignore`. No commit, push or upload is performed.
