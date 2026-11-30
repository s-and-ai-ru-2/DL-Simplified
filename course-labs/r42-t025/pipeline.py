from array import array
import json
from pathlib import Path
from types import MappingProxyType
from typing import Dict, List, Sequence, Tuple


class ContaminationError(ValueError):
    """Raised when data leakage or split contamination is detected."""


class Int64Matrix:
    """Lightweight, zero-dependency 2D int64 container with explicit shape and dtype."""

    def __init__(self, rows: List[List[int]]):
        self._rows = [array("q", r) for r in rows]
        num_rows = len(self._rows)
        num_cols = len(self._rows[0]) if num_rows > 0 else 0
        self.shape: Tuple[int, int] = (num_rows, num_cols)
        self.dtype: str = "int64"

    def tolist(self) -> List[List[int]]:
        return [list(r) for r in self._rows]


class Int64Vector:
    """Lightweight, zero-dependency 1D int64 container with explicit shape and dtype."""

    def __init__(self, values: List[int]):
        self._data = array("q", values)
        self.shape: Tuple[int] = (len(self._data),)
        self.dtype: str = "int64"

    def tolist(self) -> List[int]:
        return list(self._data)


class WhitespaceVocabPipeline:
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, max_len: int = 4):
        self.max_len = max_len
        self._vocab: Dict[str, int] = {}
        self._train_ids: set = set()
        self._is_fitted: bool = False

    @property
    def vocab(self) -> MappingProxyType:
        """Read-only view of the vocabulary so callers cannot mutate it."""
        return MappingProxyType(self._vocab)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Strict whitespace tokenization."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str for text, got {type(text).__name__}")
        return text.split()

    def fit(self, records: Sequence[dict]) -> "WhitespaceVocabPipeline":
        """Build vocabulary exclusively from training records."""
        seen_ids = set()
        for rec in records:
            rid = rec["record_id"]
            if rid in seen_ids:
                raise ContaminationError(f"Duplicate record_id '{rid}' within training set.")
            seen_ids.add(rid)

        vocab: Dict[str, int] = {
            self.PAD_TOKEN: self.PAD_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }
        next_id = 2

        for rec in records:
            for token in self.tokenize(rec["text"]):
                if token not in vocab:
                    vocab[token] = next_id
                    next_id += 1

        self._vocab = vocab
        self._train_ids = seen_ids
        self._is_fitted = True
        return self

    def transform(
        self, records: Sequence[dict], allow_train_ids: bool = False
    ) -> Tuple[Int64Matrix, Int64Vector]:
        """
        Encode records into fixed-length int64 structures without altering vocabulary.
        Rejects overlapping record_ids from training unless allow_train_ids=True.
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before calling transform().")

        if not allow_train_ids:
            for rec in records:
                rid = rec["record_id"]
                if rid in self._train_ids:
                    raise ContaminationError(
                        f"Data contamination detected: record_id '{rid}' appeared in training split."
                    )

        rows: List[List[int]] = []
        labels: List[int] = []

        for rec in records:
            tokens = self.tokenize(rec["text"])[: self.max_len]
            encoded = [self._vocab.get(tok, self.UNK_ID) for tok in tokens]
            encoded.extend([self.PAD_ID] * (self.max_len - len(encoded)))
            rows.append(encoded)
            labels.append(int(rec["label"]))

        return Int64Matrix(rows), Int64Vector(labels)


def load_fixture(path: Path = None) -> List[dict]:
    if path is None:
        path = Path(__file__).parent / "fixture.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
