"""
Tests for calculator/tool-use helpers in nanochat/engine.py.

Run: python -m pytest tests/test_calculator.py -v
"""
import pytest
from nanochat.engine import use_calculator, eval_with_timeout


class TestEvalWithTimeout:
    def test_simple_expression(self):
        assert eval_with_timeout("2 + 3") == 5

    def test_returns_none_on_error(self):
        assert eval_with_timeout("undefined_var") is None

    def test_division(self):
        assert eval_with_timeout("10 / 2") == 5.0

    def test_string_expression(self):
        # eval can return non-numeric values
        assert eval_with_timeout("'hello'") == "hello"


class TestUseCalculator:
    # Pure math expressions
    def test_addition(self):
        assert use_calculator("2 + 3") == 5

    def test_subtraction(self):
        assert use_calculator("10 - 4") == 6

    def test_multiplication(self):
        assert use_calculator("6 * 7") == 42

    def test_division(self):
        assert use_calculator("15 / 3") == 5.0

    def test_parentheses(self):
        assert use_calculator("(2 + 3) * 4") == 20

    def test_float_result(self):
        result = use_calculator("7 / 2")
        assert result == 3.5

    def test_commas_removed(self):
        assert use_calculator("1,000 + 2,000") == 3000

    def test_power_operator_blocked(self):
        assert use_calculator("2 ** 10") is None

    # String operations
    def test_string_count(self):
        assert use_calculator("'hello world'.count('o')") == 2

    def test_string_count_no_match(self):
        assert use_calculator("'abc'.count('z')") == 0

    # Safety checks
    def test_dangerous_import_blocked(self):
        assert use_calculator("__import__('os')") is None

    def test_dangerous_exec_blocked(self):
        assert use_calculator("exec('print(1)')") is None

    def test_dangerous_eval_blocked(self):
        assert use_calculator("eval('1+1')") is None

    def test_dangerous_getattr_blocked(self):
        assert use_calculator("getattr('', '__class__')") is None

    def test_disallowed_chars(self):
        # Semicolons, brackets etc. not in allowed set
        assert use_calculator("print('hi');") is None

    def test_no_count_method_rejected(self):
        # String expression without .count() is rejected
        assert use_calculator("'hello'.upper()") is None

    # Edge cases
    def test_empty_string(self):
        assert use_calculator("") is None

    def test_spaces_only(self):
        assert use_calculator("   ") is None or use_calculator("   ") == 0

    def test_zero(self):
        assert use_calculator("0") == 0

    def test_negative_result(self):
        assert use_calculator("3 - 10") == -7

    def test_decimal(self):
        assert use_calculator("0.1 + 0.2") == pytest.approx(0.3)
