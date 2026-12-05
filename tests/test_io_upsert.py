import csv
import pytest
from src.xai_eval.utils.io import upsert_results_csv


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_upsert_creates_file(tmp_path):
    path = tmp_path / "results.csv"
    rows = [{"img_path": "a.jpg", "strategy": "zeros", "auc": 0.5}]
    upsert_results_csv(rows, str(path), ["img_path", "strategy"])
    assert path.exists()
    assert len(read_rows(path)) == 1


def test_upsert_prevents_duplicates(tmp_path):
    path = tmp_path / "results.csv"
    rows = [{"img_path": "a.jpg", "strategy": "zeros", "auc": 0.5}]
    upsert_results_csv(rows, str(path), ["img_path", "strategy"])
    upsert_results_csv(rows, str(path), ["img_path", "strategy"])
    assert len(read_rows(path)) == 1


def test_upsert_updates_existing_result(tmp_path):
    path = tmp_path / "results.csv"
    upsert_results_csv([{"img_path": "a.jpg", "auc": 0.5}], str(path), ["img_path"])
    upsert_results_csv([{"img_path": "a.jpg", "auc": 0.8}], str(path), ["img_path"])
    rows = read_rows(path)
    assert len(rows) == 1
    assert float(rows[0]["auc"]) == 0.8


def test_upsert_preserves_other_results(tmp_path):
    path = tmp_path / "results.csv"
    rows = [{"img_path": "a.jpg", "auc": 0.5}, {"img_path": "b.jpg", "auc": 0.7}]
    upsert_results_csv(rows, str(path), ["img_path"])
    upsert_results_csv([{"img_path": "a.jpg", "auc": 0.9}], str(path), ["img_path"])
    result = {row["img_path"]: float(row["auc"]) for row in read_rows(path)}
    assert result == {"a.jpg": 0.9, "b.jpg": 0.7}


def test_upsert_rejects_schema_mismatch(tmp_path):
    path = tmp_path / "results.csv"
    upsert_results_csv([{"img_path": "a.jpg", "auc": 0.5}], str(path), ["img_path"])
    with pytest.raises(ValueError, match="schema mismatch"):
        upsert_results_csv([{"img_path": "b.jpg", "score": 0.7}], str(path), ["img_path"])
    assert len(read_rows(path)) == 1