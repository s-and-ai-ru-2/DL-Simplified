# Image Colourisation Autoencoder – Saved-Model Interface (R42-T040)

> [!IMPORTANT]
> **SIMULATED FIXTURE NOTICE**:
> The images in `fixture.json` are 6 synthetic 4×4 pixel matrices (all-zero and diagonal patterns) used strictly for interface verification and serialization testing.
> This fixture is **NOT** a real image dataset and must **never** be cited as evidence of real-world colourisation quality or performance.

## 1. Scope & Serialization Contract
This scoped contribution provides a production-grade, secure serialization and inference interface for image colourisation autoencoders:
1. **Safe Serialization**:
   - Model weights and architecture settings are serialized strictly as standard JSON. Untrusted `pickle` files are strictly avoided.
2. **Inference Decoupling**:
   - The reloaded model evaluates inputs independently without requiring training datasets, GPU hardware, or cloud credentials.
3. **Reproducibility Guarantee**:
   - Predictions before and after serialization agree within an explicit numerical tolerance ($10^{-5}$).
4. **Strict Schema & Version Enforcement**:
   - Verifies `schema_version = "1.0.0"`. Outdated or incompatible formats fail fast with informative exceptions.

## 2. Image Data Contract
| Field | Type | Description |
| :--- | :--- | :--- |
| `record_id` | String | Unique image identifier (`"SYN-COL-001"`) |
| `group_id` | String | Data split partition identifier (`"SPLIT-A"`) |
| `pixels` | `List[List[int]]` | 4×4 grayscale pixel matrix (`[0, 255]`) |
| `label` | Integer | Synthetic category (`0` = all-zero, `1` = diagonal) |

## 3. Real-Dataset Extension Specification
For scaling beyond this component:
- **Source**: Places365-Standard or ImageNet Grayscale-to-Color benchmarks.
- **License**: Places365 Creative Commons Attribution 4.0 (CC BY 4.0).
- **Access Requirements**: Direct HTTP archive download, no API keys or paid services required.
- **Split Design**: Scene/category-level group splitting (`group_id`) to ensure distinct scenes do not leak between train, validation, and test partitions.

## 4. Verification Check
```bash
python3 -m unittest discover -s course-labs/r42-t040 -p "test_*.py"
```
