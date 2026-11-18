from pathlib import Path

import yaml

CFG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_config_loads_and_matches_hld():
    cfg = yaml.safe_load(CFG.read_text())
    assert cfg["seed"] == 42
    assert len(cfg["data"]["models"]) == 13
    assert len(cfg["data"]["datasets_keep"]) == 7
    assert cfg["sampling"]["n_hard"] == 1000 and cfg["sampling"]["n_regular"] == 1000
    assert abs(sum(cfg["sampling"]["split"].values()) - 1.0) < 1e-9
    assert cfg["metrics"]["ece_bins"] == 15
    assert cfg["metrics"]["bootstrap_resamples"] == 1000
    assert cfg["truncation"] == {"query_chars": 8000, "answer_tail_chars": 6000}
    assert cfg["budget"]["cap_usd"] == 75
