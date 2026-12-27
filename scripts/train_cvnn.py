"""Train one phase benchmark model with the shared AdamW trainer."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from antiglitch.cvnn.es.config import DEFAULT_PHASE_MODEL
from scripts.train_transformer_sgd import main as train


def main(argv: list[str] | None = None) -> int:
    return train(
        [
            "--model_name",
            DEFAULT_PHASE_MODEL,
            "--target_kind",
            "param5",
            "--seed",
            "123",
            "--materialize_train",
            "0",
            "--train_batch_size",
            "16",
            "--phi_head",
            "sincos",
            "--predict_uncertainty",
            "0",
            "--log_backend",
            "none",
            *(sys.argv[1:] if argv is None else argv),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
