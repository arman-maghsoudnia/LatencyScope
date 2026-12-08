# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest

from latencyscope.cli import main

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RUN_CONFIGS = sorted(p for p in CONFIGS.glob("*.yaml") if not p.name.startswith(("analyzer_", "fit_")))


@pytest.mark.parametrize("config", RUN_CONFIGS, ids=lambda p: p.stem)
def test_example_configs_run(config, tmp_path, capsys):
    out = tmp_path / "lat.csv"
    assert main(["run", str(config), "--out", str(out)]) == 0
    lat = np.loadtxt(out, skiprows=1)
    assert lat.size > 0 and np.all(np.isfinite(lat)) and np.all(lat > 0)
    assert "packets=" in capsys.readouterr().out


def test_fit_recovers_ue_preparation_time(tmp_path):
    # generate "measurements" with known parameters, then learn them back
    import yaml
    from latencyscope import Params, compute_uplink_latency
    cfg = yaml.safe_load((CONFIGS / "fit_ue_processing.yaml").read_text())
    true = Params.from_dict({**cfg["parameters"], "ue_preparation_time_sr_mean": 2.0, "ue_preparation_time_sr_std": 0.3})
    t = np.arange(1, 5001) * 101.0
    measured = compute_uplink_latency(true, t, 64, seed=123)["total"]
    csv = tmp_path / "measured.csv"
    np.savetxt(csv, measured, header="latency_ms", comments="")
    cfg["traffic"]["num_packets"] = 5000
    cfg["fit"]["grid"] = {"ue_preparation_time_sr_mean": [1.5, 1.75, 2.0, 2.25, 2.5],
                          "ue_preparation_time_sr_std": [0.1, 0.3, 0.5]}
    cfg_path = tmp_path / "fit.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    from latencyscope import cli
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli.main(["fit", str(cfg_path), "--measured", str(csv)]) == 0
    text = buf.getvalue()
    assert "ue_preparation_time_sr_mean: 2.0" in text
    assert "ue_preparation_time_sr_std: 0.3" in text
