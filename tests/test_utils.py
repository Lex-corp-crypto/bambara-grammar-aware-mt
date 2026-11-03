import json
import random

import numpy as np

from src.utils.logging import append_run, get_logger
from src.utils.reproducibility import set_seed


def test_set_seed_is_reproducible():
    set_seed(42)
    a = (random.random(), np.random.rand())
    set_seed(42)
    b = (random.random(), np.random.rand())
    assert a == b
    set_seed(43)
    assert (random.random(), np.random.rand()) != a


def test_append_run_writes_jsonl(tmp_path):
    p = tmp_path / "runs.jsonl"
    append_run({"method": "baseline", "chrf": 12.3, "note": "ɲɛ"}, str(p))
    append_run({"method": "multitask", "chrf": 13.1}, str(p))
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    assert [r["method"] for r in rows] == ["baseline", "multitask"]
    assert rows[0]["note"] == "ɲɛ"


def test_logger_no_duplicate_handlers(tmp_path):
    f = str(tmp_path / "log" / "a.log")
    l1 = get_logger("t", f)
    l2 = get_logger("t", f)
    assert l1 is l2 and len(l1.handlers) == 2
    l1.info("ok")
    assert "ok" in (tmp_path / "log" / "a.log").read_text()