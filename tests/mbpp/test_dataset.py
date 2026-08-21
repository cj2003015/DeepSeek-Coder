import json

from tests.conftest import load_module


dataset = load_module("Evaluation/MBPP/utils/dataset.py", "mbpp_dataset")


def test_mbpp_dataset_sampling_and_cumulative_few_shot_prompt(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    records = []
    for index in range(510):
        records.append(
            {
                "task_id": index,
                "text": f"prompt {index}",
                "test_list": [f"assert f({index}) == {index}"],
                "code": f"def f(x):\n\treturn {index}",
            }
        )
    (root / "mbpp.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n"
    )

    result = dataset.MBPPDataset(str(root), samplenum=2)
    assert len(result) == 1000
    assert result[0] == result[1]
    assert result[0]["task_id"] == 10
    assert len(result.prompt) == 3
    assert result.prompt[0].startswith("You are an expert Python programmer")
    assert "[BEGIN]\ndef f(x):\n    return 1\n[DONE]" in result.prompt[0]
    assert result.prompt[1].startswith(result.prompt[0])
    assert result.prompt[2].startswith(result.prompt[1])
