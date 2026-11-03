"""CI regression gate: fail if retrieval recall@10 drops >1 point vs the stored baseline.

Retrieval-only on purpose (see retrieval_eval.py's docstring): deterministic,
no LLM, no API key, no quota — so it can run on every push. Generation
quality (RAGAS) is tracked separately and is too slow/costly/noisy to gate on.

The config under test is whatever settings resolve to, so the gate can be
pointed at a deliberately bad config without editing code:
    DOCINTEL_CHUNK_SIZE=120 pytest tests/test_retrieval_regression.py   # should FAIL
"""
import json
from pathlib import Path

import pytest

from docintel.config import settings
from docintel.image_store import ImageStore
from docintel.retrieval_eval import default_metrics, validate_golden_set

ROOT = Path(__file__).resolve().parent.parent
BASELINE = json.loads((ROOT / "eval" / "baseline_retrieval.json").read_text())
MAX_RECALL_DROP = 0.01      # 1 point on a 0-1 scale


@pytest.fixture(scope="module")
def index_dir():
    d = Path(settings.index_dir)
    if not (d / "manifest.json").exists():
        from docintel.index_build import build
        build(ROOT / "sample_docs", d)
    return d


@pytest.fixture(scope="module")
def metrics(index_dir):
    return default_metrics(index_dir)


def test_golden_set_spans_exist(index_dir):
    ids = {c.chunk_id for c in ImageStore.load(index_dir).chunks}
    assert validate_golden_set(ROOT / "sample_docs", ids) == []


@pytest.mark.parametrize("category", ["answerable", "full", "partial", "chart_only"])
def test_recall_at_10_not_regressed(metrics, category):
    got = metrics["summary"][category]["recall@10"]
    want = BASELINE["summary"][category]["recall@10"]
    print(f"{category}: recall@10 {got:.4f} (baseline {want:.4f}, chunk_size={settings.chunk_size})")
    assert got >= want - MAX_RECALL_DROP, (
        f"{category} recall@10 regressed: {got:.4f} < baseline {want:.4f} - {MAX_RECALL_DROP} "
        f"(chunk_size={settings.chunk_size}, strategy={settings.chunking_strategy})"
    )
