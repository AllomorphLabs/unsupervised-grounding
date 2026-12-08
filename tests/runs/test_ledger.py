"""The results ledger: lines are appended, a pair's line reads its folder, and the report holds back
a condition's summary until every registered pair of it is done (pre-registration §3.4)."""

import json

from grounding.runs import ledger


def _pair_line(condition, k, acc, status="ok", control=None, hours=2.0):
    return {
        "kind": "pair", "finished": "2026-12-09T00:00:00+00:00", "condition": condition,
        "pair": k, "control": control, "status": status, "gpu_hours": hours,
        "result": {"modulo_symmetry": acc, "search_failure": False},
    }  # fmt: skip


def test_ledger_sits_beside_the_runs_folder(tmp_path):
    assert ledger.ledger_path(tmp_path / "runs") == tmp_path / "results" / "ledger.jsonl"


def test_lines_are_appended(tmp_path):
    path = tmp_path / "results" / "ledger.jsonl"
    ledger.append({"kind": "event", "time": "t", "text": "a"}, path)
    ledger.append({"kind": "event", "time": "t", "text": "b"}, path)
    assert [r["text"] for r in ledger.read(path)] == ["a", "b"]


def test_report_holds_back_an_incomplete_condition(tmp_path):
    path = tmp_path / "ledger.jsonl"
    n = ledger.REGISTERED["noise-floor"]
    for k in range(n - 1):
        ledger.append(_pair_line("noise-floor", k, 0.8), path)
    text = ledger.report(path)
    assert f"| noise-floor | {n} | {n - 1} | 0 |" in text
    assert "accuracy up to symmetry" not in text  # not yet complete
    ledger.append(_pair_line("noise-floor", n - 1, 0.6), path)
    text = ledger.report(path)
    assert "**noise-floor**: 10 pairs; accuracy up to symmetry mean 78.0%" in text


def test_a_rerun_replaces_a_failed_line_and_controls_count_apart(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append(_pair_line("ladder-1", 0, None, status="failed"), path)
    ledger.append(_pair_line("ladder-1", 0, 0.7), path)
    ledger.append(_pair_line("ladder-1", 0, 0.3, control="cooccurrence", hours=0.5), path)
    text = ledger.report(path)
    assert "| ladder-1 | 15 | 1 | 0 | cooccurrence: 1 | 2.00 |" in text


def test_pair_entry_reads_the_pairs_folder(tmp_path):
    pair = tmp_path / "runs" / "ladder-1" / "pair-000"
    (pair / "analysis").mkdir(parents=True)
    (pair / "pipeline-exact.json").write_text(json.dumps({"modulo_symmetry": 0.7, "exact": 0.1}))
    (pair / "analysis" / "measures-exact.json").write_text(json.dumps({
        "selected_reading": {"things": [1], "places": [2]}, "selected_is_true": False,
        "objective_diagnostic": {"image_of_truth": True, "search_failure": False},
    }))  # fmt: skip
    e = ledger.pair_entry(pair, "ladder-1", 0, None, {"align": 3600.0, "skipped": ["data"]})
    assert e["gpu_hours"] == 1.0 and e["status"] == "ok"
    assert e["result"]["modulo_symmetry"] == 0.7 and e["result"]["image_of_truth"] is True
    assert set(e["fingerprint"]) == {"data", "models", "align", "scores"}
