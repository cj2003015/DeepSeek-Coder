import gzip
import json

import numpy as np
import pytest

from tests.conftest import load_module


load_module("Evaluation/HumanEval/human_eval/data.py", "he_eval_pkg.data")
load_module("Evaluation/HumanEval/human_eval/execution.py", "he_eval_pkg.execution")
evaluation = load_module(
    "Evaluation/HumanEval/human_eval/evaluation.py", "he_eval_pkg.evaluation"
)


def test_estimate_pass_at_k_scalar_and_array_inputs():
    assert evaluation.estimate_pass_at_k(10, [0, 2], 1).tolist()[:1] == [0.0]
    assert evaluation.estimate_pass_at_k(10, [0, 2], 1)[1] == pytest.approx(0.2)
    result = evaluation.estimate_pass_at_k([10, 5], np.array([1, 5]), 2)
    assert result[0] == pytest.approx(1 - (9 * 8) / (10 * 9))
    assert result[1] == 1.0


def test_estimate_pass_at_k_length_mismatch_and_all_remaining_success():
    with pytest.raises(AssertionError):
        evaluation.estimate_pass_at_k([1], [0, 0], 1)
    assert evaluation.estimate_pass_at_k(3, [1], 3).tolist() == [1.0]


def _problem(**overrides):
    problem = {
        "task_id": "task/0",
        "prompt": "def f(x):\n    return x\n",
        "test": "assert f(1) == 1",
    }
    problem.update(overrides)
    return problem


def test_process_humaneval_test_python_and_example_test():
    sample = {"task_id": "task/0", "prompt": _problem()["prompt"], "generation": "def f(x):\n    return x"}
    result = evaluation.process_humaneval_test(
        sample, {"task/0": _problem(example_test="assert f(2) == 2")}, example_test=True
    )
    assert "import math" in result
    assert "assert f(2) == 2" in result


def test_process_humaneval_test_cpp_deduplicates_prompt_imports():
    prompt = "#include<algorithm>\nint f() {\n"
    sample = {"task_id": "task/0", "prompt": prompt, "generation": "return 1;\n}"}
    result = evaluation.process_humaneval_test(
        sample,
        {"task/0": _problem(prompt=prompt)},
        language="cpp",
    )
    assert result.count("#include<algorithm>") == 0
    assert "#include<vector>" in result


def test_process_humaneval_test_java_and_cs():
    sample = {"task_id": "task/0", "prompt": "", "generation": "class Solution {}"}
    problems = {"task/0": _problem()}
    assert evaluation.process_humaneval_test(sample, problems, language="java").startswith(
        "class Solution {}"
    )
    cs = evaluation.process_humaneval_test(sample, problems, language="cs")
    assert "using System.Linq;" in cs


@pytest.mark.parametrize("language", ["js", "javascript", "ts", "sh", "go"])
def test_process_humaneval_test_passthrough_languages(language):
    sample = {"task_id": "task/0", "prompt": "", "generation": "generated()"}
    assert evaluation.process_humaneval_test(
        sample, {"task/0": _problem()}, language=language
    ) == "generated()\nassert f(1) == 1"


def test_process_humaneval_test_rust_and_php_variants():
    sample = {"task_id": "task/0", "prompt": "prompt", "generation": "body"}
    rust = evaluation.process_humaneval_test(
        sample,
        {"task/0": _problem(declaration="fn f() { }\n")},
        language="rust",
    )
    assert rust.startswith("\nfn main(){")
    assert "fn f() { }" in rust

    php = evaluation.process_humaneval_test(
        sample, {"task/0": _problem()}, language="php"
    )
    assert php.startswith("<?php\n")
    already_php = evaluation.process_humaneval_test(
        {"task_id": "task/0", "prompt": "", "generation": "<?php\nbody"},
        {"task/0": _problem()},
        language="php",
    )
    assert already_php.startswith("<?php\n")
    assert already_php.endswith("?>")


def test_process_humaneval_test_mbpp_uses_generation_and_tests():
    sample = {"task_id": "task/0", "generation": "generated()"}
    problems = {"task/0": {"test": ["assert generated()"]}}
    assert evaluation.process_humaneval_test(sample, problems, is_mbpp=True) == (
        "generated()\nassert generated()"
    )


def test_stream_jsonl_all_plain_and_gzip(tmp_path):
    records = [{"id": 1}, {"id": 2}]
    plain = tmp_path / "records.jsonl"
    plain.write_text('{"id": 1}\n\n{"id": 2}\n')
    gz = tmp_path / "records.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record) + "\n")
    assert evaluation.stream_jsonl_all(str(plain)) == records
    assert evaluation.stream_jsonl_all(str(gz)) == records
