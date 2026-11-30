# GTZAN Music Genres – CNN: Audio Error-Analysis Smoke Pipeline (R42-T038)

> [!IMPORTANT]
> **SIMULATED FIXTURE NOTICE**:
> The waveforms in `fixture.json` are synthetic 8-sample audio shapes (silence arrays and alternating impulses) sampled at 8000 Hz.
> They are strictly intended for testing audio processing shapes, error analysis categorization, and interface pipeline correctness.
> They do **NOT** represent real musical genres and must **never** be cited as evidence of real-world acoustic classification accuracy.

## 1. Scope & Purpose
This scoped component provides an automated error-analysis reporting framework for audio classification workflows under `DL-Simplified`. It verifies that prediction errors are accurately categorized, logged with stable record IDs, and aggregated without dropping or hallucinating misclassifications.

## 2. Audio Fixture Contract
| Field | Type | Description |
| :--- | :--- | :--- |
| `record_id` | String | Unique audio record identifier (`"SYN-AUDIO-001"`) |
| `group_id` | String | Artist/Collection partition identifier (`"ARTIST-A"`) |
| `sample_rate`| Integer | Sampling frequency in Hz (`8000`) |
| `samples` | `List[float]` | 8-sample waveform normalized to `[-1.0, 1.0]` |
| `label` | Integer | Binary classification (`0` = all-zero silence, `1` = alternating impulse) |

## 3. Real-Dataset Extension Specification
For scaling beyond this component to the full GTZAN dataset:
- **Source**: Marsyas GTZAN Music Genre Collection (`marsyas.info/downloads/datasets.html`).
- **License**: Public research dataset / Non-commercial academic research use.
- **Access Requirements**: Direct public download of 1,000 30-second audio files across 10 musical genres.
- **Split Design**: Artist/Album-level group splitting (`group_id`) to ensure clips from the same original track/performer do not leak between training and testing partitions.

## 4. Verification Check
```bash
python3 -m unittest discover -s course-labs/r42-t038 -p "test_*.py"
```
