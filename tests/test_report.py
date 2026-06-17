"""
Tests for nanochat/report.py - report generation utilities.

Run: python -m pytest tests/test_report.py -v
"""
import os
import datetime
import pytest
from nanochat.report import (
    run_command,
    get_system_info,
    estimate_cost,
    slugify,
    extract,
    extract_timestamp,
    DummyReport,
    Report,
)


class TestRunCommand:
    def test_echo(self):
        result = run_command("echo hello")
        assert result == "hello"

    def test_failing_command(self):
        result = run_command("false")
        assert result is None or result == ""

    def test_nonexistent_command(self):
        result = run_command("nonexistent_command_xyz_12345")
        assert result is None

    def test_timeout_command(self):
        result = run_command("sleep 100")
        assert result is None


class TestGetSystemInfo:
    def test_returns_dict(self):
        info = get_system_info()
        assert isinstance(info, dict)

    def test_has_expected_keys(self):
        info = get_system_info()
        expected_keys = ['hostname', 'platform', 'python_version', 'torch_version',
                         'cpu_count', 'cpu_count_logical', 'memory_gb', 'user',
                         'nanochat_base_dir', 'working_dir']
        for key in expected_keys:
            assert key in info, f"Missing key: {key}"

    def test_memory_positive(self):
        info = get_system_info()
        assert info['memory_gb'] > 0

    def test_cpu_count_positive(self):
        info = get_system_info()
        assert info['cpu_count'] > 0 or info['cpu_count'] is None
        assert info['cpu_count_logical'] > 0


class TestEstimateCost:
    def test_no_gpu(self):
        gpu_info = {"available": False}
        assert estimate_cost(gpu_info) is None

    def test_h100_rate(self):
        gpu_info = {
            "available": True,
            "count": 8,
            "names": ["NVIDIA H100 80GB HBM3"],
            "memory_gb": [80.0] * 8,
        }
        cost = estimate_cost(gpu_info, runtime_hours=2.0)
        assert cost is not None
        assert cost["gpu_type"] == "NVIDIA H100 80GB HBM3"
        assert cost["hourly_rate"] == 3.00 * 8
        assert cost["estimated_total"] == 3.00 * 8 * 2.0

    def test_a100_rate(self):
        gpu_info = {
            "available": True,
            "count": 1,
            "names": ["NVIDIA A100-SXM4-80GB"],
            "memory_gb": [80.0],
        }
        cost = estimate_cost(gpu_info)
        assert cost["hourly_rate"] == 1.79

    def test_unknown_gpu_default_rate(self):
        gpu_info = {
            "available": True,
            "count": 2,
            "names": ["Unknown GPU XYZ"],
            "memory_gb": [16.0, 16.0],
        }
        cost = estimate_cost(gpu_info)
        assert cost["hourly_rate"] == 2.0 * 2

    def test_no_runtime(self):
        gpu_info = {
            "available": True,
            "count": 1,
            "names": ["NVIDIA V100"],
            "memory_gb": [16.0],
        }
        cost = estimate_cost(gpu_info)
        assert cost["estimated_total"] is None


class TestSlugify:
    def test_basic(self):
        assert slugify("Hello World") == "hello-world"

    def test_already_lowercase(self):
        assert slugify("hello") == "hello"

    def test_multiple_spaces(self):
        assert slugify("Base Model Training") == "base-model-training"


class TestExtract:
    def test_single_key(self):
        section = "- CORE: 0.2565\n- Other: value\n"
        result = extract(section, "CORE")
        assert result == {"CORE": "0.2565"}

    def test_multiple_keys(self):
        section = "- ARC-Easy: 75.0\n- MMLU: 60.0\n- Noise: xyz\n"
        result = extract(section, ["ARC-Easy", "MMLU"])
        assert result == {"ARC-Easy": "75.0", "MMLU": "60.0"}

    def test_key_not_found(self):
        section = "- Other: value\n"
        result = extract(section, "CORE")
        assert result == {}

    def test_string_key_wraps_to_list(self):
        section = "- X: 42\n"
        result = extract(section, "X")
        assert result == {"X": "42"}


class TestExtractTimestamp:
    def test_valid_timestamp(self):
        content = "timestamp: 2026-01-15 10:30:00\nother stuff"
        ts = extract_timestamp(content, "timestamp:")
        assert ts == datetime.datetime(2026, 1, 15, 10, 30, 0)

    def test_no_matching_prefix(self):
        content = "something else: 2026-01-15 10:30:00"
        ts = extract_timestamp(content, "timestamp:")
        assert ts is None

    def test_malformed_timestamp(self):
        content = "timestamp: not-a-date"
        ts = extract_timestamp(content, "timestamp:")
        assert ts is None


class TestDummyReport:
    def test_log_noop(self):
        r = DummyReport()
        assert r.log("section", []) is None

    def test_reset_noop(self):
        r = DummyReport()
        assert r.reset() is None


class TestReport:
    def test_log_creates_file(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Test Section", [{"key": "value"}])
        assert os.path.exists(path)
        with open(path) as f:
            content = f.read()
        assert "## Test Section" in content
        assert "key: value" in content

    def test_log_string_data(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Notes", ["Some plain text\n"])
        with open(path) as f:
            content = f.read()
        assert "Some plain text" in content

    def test_log_float_formatting(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Metrics", [{"loss": 0.123456789}])
        with open(path) as f:
            content = f.read()
        assert "0.1235" in content

    def test_log_large_int_formatting(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Stats", [{"count": 100000}])
        with open(path) as f:
            content = f.read()
        assert "100,000" in content

    def test_log_skips_falsy(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Mixed", [None, {}, "", {"valid": "data"}])
        with open(path) as f:
            content = f.read()
        assert "valid: data" in content

    def test_log_slug_filename(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Base Model Training", [])
        assert "base-model-training.md" in path

    def test_reset_clears_files(self, tmp_path):
        report = Report(str(tmp_path))
        report.log("Test Section", [{"key": "val"}])
        report.reset()
        header_path = os.path.join(str(tmp_path), "header.md")
        assert os.path.exists(header_path)
        with open(header_path) as f:
            content = f.read()
        assert "Run started:" in content
