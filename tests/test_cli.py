"""Tests for the rag_cli.py entry point: `query` and `eval` subcommands.

Runs fully offline against the vendored corpus/eval set. `eval` is exercised
in a tmp copy of data/ so it doesn't rewrite the committed reports/metrics.json.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import rag_cli

ROOT = Path(__file__).resolve().parents[1]


def test_query_prints_top_hit(capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    rc = rag_cli.main(["query", "Which planet is closest to the Sun?", "-k", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "mercury" in out.lower()


def test_query_relevance_gate_declines(capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    rc = rag_cli.main(["query", "how to bake sourdough bread", "--min-score", "0.9"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "relevance gate" in out.lower()


def test_eval_writes_report_with_valid_metrics(tmp_path, monkeypatch, capsys):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    monkeypatch.chdir(tmp_path)

    rc = rag_cli.main(["eval"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "Recall@3" in out

    report_path = tmp_path / "reports" / "metrics.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    for section in ("baseline_unigram", "improved_bigram"):
        for k in ("1", "3", "5"):
            metrics = report[section][k]
            assert 0.0 <= metrics["recall_at_k"] <= 1.0
            assert 0.0 <= metrics["mrr_at_k"] <= 1.0
