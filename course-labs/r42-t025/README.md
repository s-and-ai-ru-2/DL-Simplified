# R42-T025: Explicit Preprocessing Contract — IMDB Sentiment (LSTM)

> **Disclaimer:** The `fixture.json` dataset in this directory is a **synthetic 6-record fixture** created strictly for offline pipeline verification and contract testing. It is **not** the real IMDB dataset and must not be used to claim real-world or model accuracy performance.

## Pipeline Contract
- **Input Schema:** List of dictionaries with keys `record_id` (`str`), `text` (`str`), and `label` (`int`).
- **Tokenization:** Deterministic whitespace splitting (`str.split()`).
- **Vocabulary Policy:** Fitted exclusively on the training split (`<PAD> -> 0`, `<UNK> -> 1`). Public `transform()` exposes a read-only `MappingProxyType` vocabulary and maps any unseen token to `1` (`<UNK>`).
- **Contamination Guard:** `transform()` rejects any evaluation record whose `record_id` overlaps with training IDs unless `allow_train_ids=True` is explicitly passed.
- **Outputs:** Tuple `(X, y)` where `X` has shape `(N, max_len)` (`int64`) and `y` has shape `(N,)` (`int64`).

## Environment & Versions
- **Python:** 3.13.15 (CPU-only, standard-library-only implementation using `array.array('q')` for `int64` storage)

## Verification Command
Run: `python3 -m unittest discover -s course-labs/r42-t025 -p "test_*.py"`
