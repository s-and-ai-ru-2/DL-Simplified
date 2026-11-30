# Chest X-Ray Pneumonia – CNN: Interface Robustness Smoke Pipeline (R42-T039)

> [!IMPORTANT]
> **SIMULATED FIXTURE NOTICE**:
> The images in `fixture.json` are 6 synthetic 4×4 pixel matrices (all-zero and diagonal patterns) used strictly for interface contract and robustness testing.
> This fixture is **NOT** clinical medical imaging and must **never** be cited as evidence of real-world or diagnostic pneumonia detection.

## 1. Scope & Tested Robustness Properties
This scoped contribution tests specific interface robustness guarantees for image processing pipelines under `DL-Simplified`:
1. **Permutation Invariance (Valid Transformation)**:
   - Validates that changing the batch arrival sequence of images preserves identical predictions and probabilities when aligned by `record_id`.
2. **Strict Rejection of Unsupported Inputs (Failure Case)**:
   - Validates that spatial shape mismatches (e.g., non-4×4 grids) or missing schema fields trigger explicit `ValueError` exceptions rather than silent corruption.
3. **Explicit Non-Claim**:
   - This test strictly asserts interface contract robustness and does **not** claim broad adversarial or clinical robustness.

## 2. Image Data Contract
| Field | Type | Description |
| :--- | :--- | :--- |
| `record_id` | String | Unique patient scan identifier (`"SYN-CXR-001"`) |
| `group_id` | String | Patient identifier partition (`"PATIENT-A"`) |
| `pixels` | `List[List[int]]` | 4×4 grayscale pixel matrix (`[0, 255]`) |
| `label` | Integer | Binary classification (`0` = normal/negative, `1` = pneumonia/positive) |

## 3. Real-Dataset Extension Specification
For scaling beyond this component:
- **Source**: Guangzhou Women and Children's Medical Center Chest X-Ray Dataset (`Kaggle: paultimothymooney/chest-xray-pneumonia`).
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Access Requirements**: Direct public download, no private hospital credentials required.
- **Split Design**: Patient-level group splitting (`group_id`) to ensure images from the same individual never co-occur across training and testing partitions.

## 4. Verification Check
```bash
python3 -m unittest discover -s course-labs/r42-t039 -p "test_*.py"
```
