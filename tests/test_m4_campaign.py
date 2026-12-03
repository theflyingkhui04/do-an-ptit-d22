"""SYNTHETIC campaign records; no serving subprocess is launched."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import aggregate_results as agg
from test_aggregate_results import make_record, spec_metrics


@pytest.mark.parametrize("treatment", ["eagle_fixed", "eagle_adaptive"])
def test_new_treatments_aggregate_native_metrics_and_variance(tmp_path, treatment):
    rows = [make_record(lane=treatment, repeat_id=f"r{i:03d}", tpot_ms=20+i,
                        server_metrics=spec_metrics(accepted=2, drafted=3, steps=1)) for i in range(1, 6)]
    path = tmp_path / "raw.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    result = agg.aggregate_raw_jsonls([path])[0]
    assert result["alpha"] == pytest.approx(2/3)
    assert result["tau"] == 3
    assert result["n_runs"] == 5 and isinstance(result["variance_flag"], bool)
    rows[-1]["success"] = False
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError): agg.aggregate_raw_jsonls([path])


def test_adaptive_zero_drafts_undefined_alpha(tmp_path):
    record = make_record(lane="eagle_adaptive", server_metrics=spec_metrics(accepted=0, drafted=0, steps=0))
    path = tmp_path / "raw.jsonl"; path.write_text(json.dumps(record))
    assert agg.aggregate_raw_jsonls([path])[0]["alpha"] == "N/A"


