"""
Tests for nanochat/execution.py - sandboxed code execution.

Run: python -m pytest tests/test_execution.py -v
"""
import pytest
from nanochat.execution import (
    ExecutionResult,
    WriteOnlyStringIO,
    chdir,
    execute_code,
)

# 1GB memory limit - generous enough for subprocess overhead
_1GB = 1024 * 1024 * 1024


class TestExecutionResult:
    def test_repr_success(self):
        r = ExecutionResult(success=True, stdout="hello\n", stderr="")
        s = repr(r)
        assert "success=True" in s
        assert "hello" in s

    def test_repr_timeout(self):
        r = ExecutionResult(success=False, stdout="", stderr="", timeout=True)
        s = repr(r)
        assert "timeout=True" in s

    def test_repr_memory_exceeded(self):
        r = ExecutionResult(success=False, stdout="", stderr="", memory_exceeded=True)
        assert "memory_exceeded=True" in repr(r)

    def test_repr_error(self):
        r = ExecutionResult(success=False, stdout="", stderr="", error="NameError: x")
        assert "NameError" in repr(r)

    def test_repr_minimal(self):
        r = ExecutionResult(success=False, stdout="", stderr="")
        s = repr(r)
        assert "success=False" in s
        assert "timeout" not in s
        assert "memory_exceeded" not in s


class TestWriteOnlyStringIO:
    def test_read_raises(self):
        sio = WriteOnlyStringIO()
        with pytest.raises(IOError):
            sio.read()

    def test_readline_raises(self):
        sio = WriteOnlyStringIO()
        with pytest.raises(IOError):
            sio.readline()

    def test_readlines_raises(self):
        sio = WriteOnlyStringIO()
        with pytest.raises(IOError):
            sio.readlines()

    def test_not_readable(self):
        sio = WriteOnlyStringIO()
        assert sio.readable() is False

    def test_write_works(self):
        sio = WriteOnlyStringIO()
        sio.write("hello")
        assert sio.getvalue() == "hello"


class TestChdir:
    def test_chdir_dot_is_noop(self):
        import os
        cwd = os.getcwd()
        with chdir("."):
            assert os.getcwd() == cwd
        assert os.getcwd() == cwd

    def test_chdir_changes_and_restores(self, tmp_path):
        import os
        original = os.getcwd()
        with chdir(str(tmp_path)):
            assert os.getcwd() == str(tmp_path)
        assert os.getcwd() == original


class TestExecuteCode:
    def test_simple_print(self):
        result = execute_code("print('hello world')", maximum_memory_bytes=_1GB)
        assert result.success is True
        assert "hello world" in result.stdout

    def test_syntax_error(self):
        result = execute_code("if True print('bad')", maximum_memory_bytes=_1GB)
        assert result.success is False
        assert result.error is not None
        assert "SyntaxError" in result.error

    def test_runtime_error(self):
        result = execute_code("x = 1 / 0", maximum_memory_bytes=_1GB)
        assert result.success is False
        assert "ZeroDivisionError" in result.error

    def test_name_error(self):
        result = execute_code("print(undefined_variable)", maximum_memory_bytes=_1GB)
        assert result.success is False
        assert "NameError" in result.error

    def test_stdout_capture(self):
        result = execute_code("for i in range(3): print(i)", maximum_memory_bytes=_1GB)
        assert result.success is True
        assert "0" in result.stdout
        assert "1" in result.stdout
        assert "2" in result.stdout

    def test_stderr_capture(self):
        result = execute_code("import sys; sys.stderr.write('warn\\n')", maximum_memory_bytes=_1GB)
        assert result.success is True
        assert "warn" in result.stderr

    def test_timeout(self):
        result = execute_code("import time; time.sleep(100)", timeout=1.0)
        assert result.success is False
        assert result.timeout is True

    def test_empty_code(self):
        result = execute_code("", maximum_memory_bytes=_1GB)
        assert result.success is True
        assert result.stdout == ""

    def test_multiline_code(self):
        code = """
def add(a, b):
    return a + b
print(add(2, 3))
"""
        result = execute_code(code, maximum_memory_bytes=_1GB)
        assert result.success is True
        assert "5" in result.stdout

    def test_import_math(self):
        result = execute_code("import math; print(math.pi)", maximum_memory_bytes=_1GB)
        assert result.success is True
        assert "3.14" in result.stdout
