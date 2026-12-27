import pytest

from scripts import eggroll_es_cvnn


def test_es_require_device_flag_fails_loud(monkeypatch):
    monkeypatch.setattr(eggroll_es_cvnn.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(eggroll_es_cvnn.torch.cuda, "device_count", lambda: 0)

    with pytest.raises(RuntimeError) as ei:
        eggroll_es_cvnn.main(
            [
                "--device",
                "cuda",
                "--require_device",
                "cuda",
                "--generations",
                "1",
                "--population_size",
                "2",
                "--eval_batches_per_member",
                "1",
                "--train_batch_size",
                "2",
                "--num_workers",
                "0",
                "--model_name",
                "param_encoder",
                "--target_kind",
                "param5",
            ]
        )
    msg = str(ei.value)
    assert "torch.version.cuda" in msg
    assert "sys.executable" in msg
