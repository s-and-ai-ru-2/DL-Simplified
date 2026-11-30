# Malaria Cell Images – CNN: CPU Smoke Test Component (R42-T036)

> [!IMPORTANT]
> **SIMULATED FIXTURE NOTICE**:
> The dataset in `fixture.json` consists of 6 synthetic 4×4 images used solely for interface verification and offline smoke testing.
> This fixture is **NOT** the real clinical Malaria dataset and must **never** be cited as evidence of real-world or diagnostic performance.

## 1. Scope & Purpose
This scoped contribution provides a deterministic, lightweight CPU smoke test for image classification pipelines under `DL-Simplified`. It verifies end-to-end interface execution (data loading, schema validation, group-aware splitting, forward passes, finite loss calculation, and bounded update steps) without requiring GPU hardware, external downloads, or credentials.

## 2. Data Contract & Schema
Each record in `fixture.json` adheres to:
| Field | Type | Description |
| :--- | :--- | :--- |
| `record_id` | String | Unique record identifier (e.g., `"SYN-MAL-001"`) |
| `group_id` | String | Group/donor partition identifier (e.g., `"DONOR-G1"`) |
| `pixels` | `List[List[int]]` | 4×4 grayscale pixel matrix (`[0, 255]`) |
| `label` | Integer | Binary classification (`0` = uninfected/all-zero, `1` = parasitized/diagonal) |

## 3. Operational Bounds
- **Sample Count**: $\le 32$ samples (fixture has 6).
- **Training Steps**: $\le 20$ update steps (or 1 epoch).
- **Seed**: Fixed seed (`seed = 42`) for full determinism.
- **Model**: Deterministic CPU-only baseline (NumPy / Standard Library).

## 4. Real-Dataset Extension Specification
For scaling beyond this smoke test to real-world training:
- **Source**: NIH / Kaggle Malaria Cell Images Dataset (`cell_images/`).
- **License**: Public domain / CC0 (NIH Open Access).
- **Access Requirements**: Direct public archive download, no authentication or HIPAA credentials required.
- **Split Design**: Patient/slide-level group splitting (`group_id`) to prevent intra-patient correlation leakage between train, validation, and test partitions.

## 5. Verification Commands
```bash
python3 -m unittest discover -s course-labs/r42-t036 -p "test_*.py"
```
