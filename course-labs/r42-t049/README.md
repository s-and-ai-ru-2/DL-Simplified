# R42-T049: Transfer Learning Comparison – MobileNet vs ResNet on CIFAR-10 (Input Perturbation Test)

> **Disclaimer:** All results produced by this module are **synthetic pipeline verification outputs only**. They do not represent CIFAR-10 classification performance, transfer-learning accuracy, or broad adversarial robustness.

## Overview
- **Task:** Verify record-order invariance after `record_id` alignment and strict rejection of unsupported inputs (missing required fields, `4x4` shape mismatches, unseen labels, and cross-split group leakage).
- **Runtime:** Offline, CPU-only, Python standard library only, fixed seed (`42`).

## Synthetic Data Contract (`fixture.json`)
Six `4x4` grayscale synthetic images (3 all-zero images labelled `0`; 3 white-diagonal `255` images labelled `1`):
- `record_id` (`str`): Unique identifier (`syn_001` to `syn_006`).
- `group_id` (`str`): Disjoint split group identifier (`grp_train_*`, `grp_val_*`, `grp_test_*`).
- `pixels` (`list[list[int]]`): `4x4` integer grid in `[0, 255]`.
- `label` (`int`): Binary class (`0` or `1`).

## Perturbation & Rejection Guarantees
- **Valid transformation:** Deterministic shuffling of independent image records preserves ID-aligned outputs for both `mobilenet_smoke_pred` and `resnet_smoke_pred`.
- **Rejected inputs:** Missing fields, non-`4x4` pixel grids, out-of-range pixel values, unseen labels outside `{0, 1}`, and overlapping `group_id`s across splits raise `ValueError`.

## Running Checks
```bash
python3 -m unittest discover -s course-labs/r42-t049 -p "test_*.py"
```

## Optional Real-Data Extension
Extending this perturbation check to the real **MobileNet vs ResNet on CIFAR-10** benchmark requires separately recording:
1. **Source & Licence:** Official CIFAR-10 dataset source and terms of use, plus pretrained ImageNet backbone weights/licenses.
2. **Access Requirements:** Local dataset cache or framework download credentials outside version control.
3. **Split Design:** Explicit train/validation/test split isolating the official CIFAR-10 test set from any validation tuning and preserving deterministic preprocessing.
