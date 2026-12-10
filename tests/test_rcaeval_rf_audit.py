"""Leakage regression checks for the RCAEval RF audit."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from audit_rcaeval_rf import feature_groups
from audit_rcaeval_uncapped_rule import z_by_channel
from prepare_rcaeval_phase1 import canonical
from run_rcaeval_nested_dev import diagnostic_features


@pytest.mark.parametrize("task", ["GNN1", "GNN2"])
def test_rf_features_do_not_depend_on_identifiers_or_targets(task):
    anchor = np.arange(14).reshape(2, 7)
    frames = np.arange(28).reshape(2, 2, 7)
    features = diagnostic_features(("OB_cpu_adservice", 1, [(0, 1)], anchor, frames, 1), task)[0]
    changed = diagnostic_features(("SS_mem_carts", 0, [(0, 1)], anchor, frames, 0), task)[0]
    np.testing.assert_array_equal(features, changed)
    assert features.shape[1] == feature_groups(task)[1]


@pytest.mark.parametrize("width", [15, 30])
def test_metric_values_at_or_after_observation_end_do_not_change_input(tmp_path, width):
    path = tmp_path / "synthetic.parquet"
    time = np.arange(-180, 181, dtype=float) + 1000
    gauge = np.sin(time)
    counter = np.cumsum(1.0 + .5*np.sin(time))
    def compute(gauge, counter):
        pq.write_table(pa.table({"time": time, "adservice_cpu": gauge, "adservice_latency-total": counter}), path)
        return z_by_channel(path, 1000, "OB", width, 0)[canonical("OB", "adservice")]
    original = compute(gauge, counter)
    gauge[time >= 1060] = 1e12
    counter[time >= 1060] = -1e12
    altered = compute(gauge, counter)
    assert np.isfinite(original[:, [2,3]]).all()
    np.testing.assert_array_equal(original, altered)
