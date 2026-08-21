import json

from tests.conftest import load_module


dataset = load_module("Evaluation/HumanEval/utils/dataset.py", "he_dataset")


def test_humaneval_dataset_sampling_and_prompt_fields(tmp_path):
    path = tmp_path / "humaneval-python.jsonl"
    records = [
        {
            "task_id": "task/0",
            "prompt": "def f():\n    pass",
            "prefix": "def f():",
            "stop_tokens": ["\nclass"],
        },
        {"task_id": "task/1", "prompt": "def g():\n    pass"},
    ]
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    root = tmp_path / "data"
    root.mkdir()
    path.rename(root / path.name)

    result = dataset.HumanEvalDataset(str(root), sample_num=2)
    assert len(result) == 4
    assert result[0] == result[1]
    assert result[0]["original_prompt"] == "def f():"
    assert result[0]["stopwords"] == ["\nclass"]
    assert result[2]["original_prompt"] == "def g():\n    pass"
    assert result[2]["stopwords"] == []


def test_humaneval_dataset_sft_prompt_wraps_input(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "humaneval-python.jsonl").write_text(
        json.dumps({"task_id": "task/0", "prompt": "def f():\n    pass"}) + "\n"
    )
    item = dataset.HumanEvalDataset(str(root), issft=True)[0]
    assert item["prompt"].startswith("Below is an instruction")
    assert "Input:\ndef f():\n    pass" in item["prompt"]
    assert item["prompt"].endswith("### Response:\n")
