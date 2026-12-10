"""End-to-end test: train then generate on a small synthetic CSV."""

import json

from clash_vae.cli import main


def test_train_then_generate(games_csv, tmp_path, capsys):
    models = tmp_path / "models"
    assert (
        main(["train", "--data", str(games_csv), "--out", str(models), "--n-games", "0", "--epochs", "2"])
        == 0
    )
    for name in ["vae.weights.h5", "guide.keras", "opponents.npy", "config.json"]:
        assert (models / name).exists()
    assert "vae_recall8_test" in json.loads((models / "config.json").read_text())["metrics"]

    capsys.readouterr()
    assert main(["generate", "--models", str(models), "-n", "3", "--candidates", "300"]) == 0
    out = capsys.readouterr().out
    assert out.count("Deck ") == 3
    assert "predicted win rate" in out


def test_missing_data_fails_cleanly(tmp_path, capsys):
    assert main(["train", "--data", str(tmp_path / "absent.csv"), "--out", str(tmp_path)]) == 1
    assert "not found" in capsys.readouterr().err


def test_missing_models_fails_cleanly(tmp_path, capsys):
    assert main(["generate", "--models", str(tmp_path)]) == 1
    assert "clash-vae train" in capsys.readouterr().err
