# Denoising Autoencoder – MNIST: Configuration Reproducibility (R42-T037)

> [!IMPORTANT]
> **SIMULATED FIXTURE NOTICE**:
> The images in `fixture.json` consist of 6 synthetic 4×4 images used solely for interface verification, schema enforcement, and configuration reproducibility testing.
> This fixture is **NOT** the real MNIST dataset and must **never** be cited as evidence of real-world or diagnostic performance.

## 1. Scope & Purpose
This contribution provides a strictly verifiable and serializable configuration mechanism for a Denoising Autoencoder pipeline under `DL-Simplified`. It validates that:
1. Reloading configurations from serialized JSON preserves bit-for-bit reproducibility.
2. Any unknown configuration keys or contradictory parameters are rejected immediately.
3. Incompatible input shapes fail fast with meaningful validation errors.
4. Updates run entirely on CPU within bounded limits (<= 20 steps, <= 32 samples).

## 2. Configuration Contract
| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | String | Format version (`"1.0.0"`) |
| `seed` | Integer | Fixed pseudo-random number seed (`42`) |
| `feature_ordering` | List[String] | Explicit order of the 16 pixel features |
| `split_ids` | Dict | Distinct non-overlapping `train_groups` and `test_groups` |
| `algorithm_settings` | Dict | Bounded parameters (`latent_dim < input_dim`, `max_steps <= 20`) |

## 3. Real-Dataset Extension Specification
For scaling beyond this smoke test:
- **Source**: Standard MNIST Handwritten Digits Dataset (`yann.lecun.com/exdb/mnist/`).
- **License**: Creative Commons Attribution-Share Alike 3.0.
- **Access Requirements**: Publicly downloadable, no credentials required.
- **Split Design**: Standard 60,000 train / 10,000 test partition, or writer-level group splitting (`group_id`) to avoid writer leakage.

## 4. Verification Check
```bash
python3 -m unittest discover -s course-labs/r42-t037 -p "test_*.py"
```
