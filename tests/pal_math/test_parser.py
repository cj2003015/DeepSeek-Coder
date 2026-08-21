import pytest

from tests.conftest import load_module


parser = load_module("Evaluation/PAL-Math/utils/parser.py", "pal_math_parser")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (" 90^{\\circ} ", "90"),
        ("\\$12\\%", "12"),
        ("5\\text{ dollars}", "5"),
        (r"\tfrac12", r"\frac{1}{2}"),
        ("k = .5", "0.5"),
        ("2.00", "2"),
        ("5j", "5i"),
        ("a and b", "ab"),
        (".5", "0.5"),
    ],
)
def test_strip_string_normalizes_common_math_forms(value, expected):
    assert parser.strip_string(value) == expected


def test_strip_string_removes_units_and_linebreaks():
    assert parser.strip_string("12\\text{ miles}\n") == "12"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (r"\frac12", r"\frac{1}{2}"),
        (r"\frac1{72}", r"\frac{1}{72}"),
        (r"\frac{1}{2}", r"\frac{1}{2}"),
    ],
)
def test_fix_fracs(value, expected):
    assert parser._fix_fracs(value) == expected


def test_fix_fracs_returns_original_for_incomplete_fraction():
    assert parser._fix_fracs(r"\frac1") == r"\frac1"


def test_fix_fracs_handles_suffixes_and_open_braces():
    assert parser._fix_fracs(r"\frac12x") == r"\frac{1}{2}x"
    assert parser._fix_fracs(r"\frac1{") == r"\frac{1}{"


def test_fix_a_slash_b_and_sqrt_special_case():
    assert parser._fix_a_slash_b("3/4") == r"\frac{3}{4}"
    assert parser._fix_a_slash_b(r"\sqrt{2}/3") == r"\frac{\sqrt{2}}{3}"
    assert parser._fix_a_slash_b("a/b") == "a/b"
    assert parser._fix_sqrt(r"\sqrt3+\sqrt{x}") == r"\sqrt{3}+\sqrt{x}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"solution \boxed{a+\frac{1}{2}}", r"a+\frac{1}{2}"),
        ("The answer is 42.", "42"),
        ("```output\n7.0\n```", "7"),
        ("There are 1,234 then -5.0", "-5"),
        ("no answer here", ""),
        (r"\boxed", ""),
        (r"\boxed{answer}", "answer"),
        (r"\boxed42", "42"),
        ("The answer is :5/", "5"),
    ],
)
def test_extract_answer_sources_and_normalizes(text, expected):
    assert parser.extract_answer(text) == expected


def test_extract_program_last_only_and_all_blocks():
    result = "```python\nfirst()\n```\n```python\nsecond()\n```"
    assert parser.extract_program(result) == "second()\n"
    assert parser.extract_program(result, last_only=False) == (
        "\n# ========\nfirst()\n\n# ========\nsecond()\n"
    )


def test_extract_program_output_uses_last_output_block():
    assert parser.extract_program_output("```output\nold\n```\n```output\nnew\n```") == "new"
    assert parser.extract_program_output("no output block") == ""


def test_parse_ground_truth_cot_shortcut():
    assert parser.parse_ground_truth(
        {"gt_cot": "worked", "gt": "5.0"}, "anything"
    ) == ("worked", "5")


@pytest.mark.parametrize(
    ("data_name", "example", "expected"),
    [
        ("math", {"solution": r"\boxed{8}"}, ("\\boxed{8}", "8")),
        ("gsm8k", {"answer": "calculation#### 12"}, ("calculation", "12")),
        ("gsm-hard", {"code": "x = 3", "target": "3"}, ("x = 3", "3")),
        ("svamp", {"Equation": "x + 1", "Answer": "4"}, ("x + 1", "4")),
        ("asdiv", {"formula": "x", "answer": "5 (units)"}, ("x", "5")),
        ("mawps", {"target": "6"}, ("None", "6")),
        ("bbh", {"target": "true"}, ("None", "true")),
    ],
)
def test_parse_ground_truth_dataset_shapes(data_name, example, expected):
    assert parser.parse_ground_truth(example, data_name) == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("3/4", "0.75"),
        ("1,234", "1234"),
        ("25%", "0.25"),
        ("2.5", "2.5"),
    ],
)
def test_parse_ground_truth_tabmwp_numeric_branches(answer, expected):
    example = {"solution": "calculation", "answer": answer, "ans_type": "integer_number"}
    assert parser.parse_ground_truth(example, "tabmwp") == ("calculation", expected)


def test_parse_ground_truth_unknown_dataset_is_not_implemented():
    with pytest.raises(NotImplementedError):
        parser.parse_ground_truth({}, "unknown")


@pytest.mark.parametrize(
    ("data_name", "example", "expected"),
    [
        ("asdiv", {"body": "A body", "question": "What?"}, "A body What?"),
        ("svamp", {"Body": "A body", "Question": "What?"}, "A body. What?"),
        (
            "tabmwp",
            {
                "table_title": "Scores",
                "table": "A | B",
                "question": "Which?",
                "choices": "1, 2",
            },
            'Read the following table regarding "Scores" and answer a question:\nA | B\nWhich? Please select from the following options: 1, 2',
        ),
        ("generic", {"problem": "A problem"}, "A problem"),
    ],
)
def test_parse_question_supported_shapes(data_name, example, expected):
    assert parser.parse_question(example, data_name) == expected


def test_parse_question_tabmwp_without_title_or_choices_and_empty_assertion():
    example = {"table_title": "", "table": "A", "question": "Q", "choices": ""}
    assert parser.parse_question(example, "tabmwp") == (
        "Read the following table and answer a question:\nA\nQ"
    )
    with pytest.raises(AssertionError):
        parser.parse_question({}, "generic")


class FakeExecutor:
    def apply(self, code):
        return " 9.0 ", {"code": code}


@pytest.mark.parametrize(
    ("result", "prompt_type", "execute", "expected"),
    [
        ("", "pal", True, (None, None)),
        ("error", "pal", True, (None, None)),
        ("```output\n5\n```", "program_only", False, ("5", None)),
        (r"\boxed{6}", "other", False, ("6", None)),
        ("```python\nprint(1)\n```", "pal", True, ("9", {"code": "print(1)\n"})),
    ],
)
def test_run_execute_branches(result, prompt_type, execute, expected):
    executor = FakeExecutor()
    assert parser.run_execute(executor, result, prompt_type, execute) == expected


def test_run_execute_pot_without_execution_uses_answer():
    assert parser.run_execute(None, "The answer is 11", "pot", False) == ("11", None)
