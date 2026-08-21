import gzip
import json

from tests.conftest import load_module


data = load_module("Evaluation/HumanEval/human_eval/data.py", "he_data")


def test_stream_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text('{"task_id": "a"}\n\n {"task_id": "b"}\n')
    assert list(data.stream_jsonl(str(path))) == [
        {"task_id": "a"},
        {"task_id": "b"},
    ]


def test_stream_jsonl_reads_gzip(tmp_path):
    path = tmp_path / "items.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fp:
        fp.write('{"task_id": "a"}\n\n{"task_id": "b"}\n')
    assert list(data.stream_jsonl(str(path))) == [
        {"task_id": "a"},
        {"task_id": "b"},
    ]


def test_write_jsonl_plain_and_append_round_trip(tmp_path):
    path = tmp_path / "items.jsonl"
    data.write_jsonl(str(path), [{"id": 1}])
    data.write_jsonl(str(path), [{"id": 2}], append=True)
    assert list(data.stream_jsonl(str(path))) == [{"id": 1}, {"id": 2}]


def test_write_jsonl_gzip_and_read_problems(tmp_path):
    path = tmp_path / "items.jsonl.gz"
    records = [{"task_id": "a", "value": 1}, {"task_id": "b", "value": 2}]
    data.write_jsonl(str(path), records)
    assert data.read_problems(str(path)) == {item["task_id"]: item for item in records}
