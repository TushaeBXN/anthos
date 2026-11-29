"""TIES merge config: both donors are diffed against their common base, never against one of themselves."""

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import merge_ties as M
import run_pipeline as P

INSTRUCT, CODER, REF = "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen2.5-7B"


def _cfg(**kw):
    args = dict(base_model=INSTRUCT, coder_model=CODER, base_weight=0.65, coder_weight=0.35,
                density=0.55, dtype="bfloat16")
    args.update(kw)
    return M.build_ties_config(**args)


def test_reference_is_the_common_base_and_both_models_are_donors():
    c = _cfg()
    assert c["merge_method"] == "ties"
    assert c["base_model"] == REF                                   # default reference
    assert [m["model"] for m in c["models"]] == [INSTRUCT, CODER]
    assert [m["parameters"]["weight"] for m in c["models"]] == [0.65, 0.35]
    assert c["tokenizer_source"] == INSTRUCT                        # chat template from the instruct donor
    assert c["parameters"]["density"] == 0.55 and c["parameters"]["normalize"] is True


@pytest.mark.parametrize("ref", [INSTRUCT, CODER])
def test_a_donor_as_reference_is_rejected(ref):
    with pytest.raises(ValueError, match="also a donor"):
        _cfg(ref_model=ref)


def test_config_round_trips_through_yaml(tmp_path):
    out = tmp_path / "merge_config.yml"
    out.write_text(yaml.safe_dump(_cfg(), sort_keys=False))
    assert yaml.safe_load(out.read_text()) == _cfg()


def test_pipeline_passes_the_reference_from_pipeline_yaml(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(P, "run", lambda cmd, log: calls.append(cmd))
    cfg = yaml.safe_load((ROOT / "pipeline.yaml").read_text())
    cfg["paths"]["merged"] = str(tmp_path / "merged")
    P.stage_merge(cfg, skip_existing=False)
    cmd = calls[0]
    assert cmd[cmd.index("--ref") + 1] == REF
    assert cmd[cmd.index("--base") + 1] == INSTRUCT
    assert cmd[cmd.index("--coder") + 1] == CODER
