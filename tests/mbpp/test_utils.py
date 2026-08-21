from tests.conftest import load_module


utils = load_module("Evaluation/MBPP/utils/utils.py", "mbpp_utils")


def test_mbpp_cleanup_helpers_handle_carriage_returns_and_stopwords():
    code = "\r```python\ndef f():\n    return 1\n```\n"
    assert utils._clean_python_code_for_sft(code) == "def f():\n    return 1"
    assert utils._clean_python_code_for_sft("x\r\ny") == "x\ny"
    assert utils._truncate_code_at_stopwords("abc\nstop", ["\nstop"]) == "abc"
