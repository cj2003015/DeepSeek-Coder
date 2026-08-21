import pytest

from tests.conftest import load_module


utils = load_module("Evaluation/HumanEval/utils/utils.py", "humaneval_utils")
mbpp_utils = load_module("Evaluation/MBPP/utils/utils.py", "mbpp_utils_shared")


def test_get_function_name_python_uses_last_definition():
    question = "import math\n\ndef helper(x):\n    return x\n\ndef solve(x):\n    return helper(x)"
    assert utils.get_function_name(question, "python") == (
        "def solve",
        "import math\ndef helper(x):\n    return x",
    )


def test_get_function_name_non_python_uses_last_line():
    assert utils.get_function_name("header\nint solve(int x) {", "cpp") == (
        "int solve(int x)",
        "header",
    )


def test_extract_generation_code_python_and_output_fallback():
    example = {
        "task_id": "HumanEval/0",
        "prompt": "def solve(x):\n    return x",
        "output": "```python\ndef solve(x):\n    return x + 1\n```",
    }
    result = utils.extract_generation_code(example, "python")
    assert result["generation"] == "\ndef solve(x):\n    return x + 1\n\n"

    fallback = {
        "task_id": "HumanEval/1",
        "prompt": "def solve(x):\n    return x",
        "gpt_completion": "plain completion",
    }
    assert utils.extract_generation_code(fallback, "python")["generation"] == (
        "def solve(x):\n    return x\nplain completion"
    )


def test_extract_generation_code_removes_java_main():
    example = {
        "task_id": "HumanEval/2",
        "prompt": "public int solve(int x) {",
        "output": (
            "```java\npublic int solve(int x) { return x; }\n"
            "public static void main(String[] args) {}\n```"
        ),
    }
    generation = utils.extract_generation_code(example, "java")["generation"]
    assert "public static void main" not in generation
    assert "public int solve(int x)" in generation


@pytest.mark.parametrize("language", ["php", "ts", "js"])
def test_extract_generation_code_appends_closing_brace(language):
    prompt = {
        "php": "function solve($x) {",
        "ts": "function solve(x) {",
        "js": "function solve(x) {",
    }[language]
    example = {
        "task_id": f"task-{language}",
        "prompt": prompt,
        "output": f"```{utils.languge_settings[language]['full_name'].lower()}\n{prompt}\n return 1;\n```",
    }
    generation = utils.extract_generation_code(example, language)["generation"]
    assert generation.endswith("}\n")


@pytest.mark.parametrize(
    "module",
    [utils, mbpp_utils],
    ids=["humaneval", "mbpp"],
)
def test_cleanup_code_python_stopwords_and_sft(module):
    assert module.cleanup_code("def f():\n    return 1\n\ndef g():\n    return 2", "python") == (
        "def f():\n    return 1\n"
    )
    fenced = "prefix\r\n```python\ndef f():\n    return 1\n```\n"
    assert module.cleanup_code(fenced, "python", issft=True) == "def f():\n    return 1"


@pytest.mark.parametrize(
    "module",
    [utils, mbpp_utils],
    ids=["humaneval", "mbpp"],
)
def test_cleanup_code_language_specific_and_custom_stopwords(module):
    assert module.cleanup_code("const x = 1;\nexport default x", "ts") == "const x = 1;"
    assert module.cleanup_code(
        "line one\nSTOP\nline two", "cpp", stop_words=["\nSTOP"]
    ) == "line one"
    assert module._truncate_code_at_stopwords("abc\none\nstop", ["\nstop"]) == "abc\none"


def test_extract_generation_code_verbose_indented_and_missing_function(capsys):
    indented = {
        "task_id": "HumanEval/3",
        "prompt": "def solve(x):\n    return x",
        "output": "```python\n    def solve(x):\n        return x\n```",
    }
    result = utils.extract_generation_code(indented, "python", verbose=True)
    assert "def solve(x)" in result["generation"]
    assert "HumanEval/3" in capsys.readouterr().out

    missing = {
        "task_id": "HumanEval/4",
        "prompt": "def solve(x):\n    return x",
        "output": "```python\nreturn 1;\n```",
    }
    assert "return 1;" in utils.extract_generation_code(missing, "python")["generation"]
