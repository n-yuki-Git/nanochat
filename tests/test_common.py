"""
Tests for nanochat/common.py - common utilities.

Run: python -m pytest tests/test_common.py -v
"""
import os
import torch
import pytest
from nanochat.common import (
    get_base_dir,
    print0,
    is_ddp_requested,
    is_ddp_initialized,
    get_dist_info,
    autodetect_device_type,
    DummyWandb,
    get_peak_flops,
    ColoredFormatter,
)


class TestGetBaseDir:
    def test_returns_string(self):
        result = get_base_dir()
        assert isinstance(result, str)

    def test_directory_exists(self):
        result = get_base_dir()
        assert os.path.isdir(result)

    def test_custom_base_dir(self, tmp_path, monkeypatch):
        custom_dir = str(tmp_path / "custom_nanochat")
        monkeypatch.setenv("NANOCHAT_BASE_DIR", custom_dir)
        result = get_base_dir()
        assert result == custom_dir
        assert os.path.isdir(custom_dir)

    def test_default_in_cache(self, monkeypatch):
        monkeypatch.delenv("NANOCHAT_BASE_DIR", raising=False)
        result = get_base_dir()
        assert "nanochat" in result


class TestPrint0:
    def test_prints_on_rank0(self, capsys, monkeypatch):
        monkeypatch.delenv("RANK", raising=False)
        print0("hello")
        captured = capsys.readouterr()
        assert "hello" in captured.out

    def test_silent_on_nonzero_rank(self, capsys, monkeypatch):
        monkeypatch.setenv("RANK", "1")
        print0("should not appear")
        captured = capsys.readouterr()
        assert "should not appear" not in captured.out

    def test_empty_string(self, capsys, monkeypatch):
        monkeypatch.delenv("RANK", raising=False)
        print0()
        captured = capsys.readouterr()
        assert captured.out == "\n"


class TestDDPFunctions:
    def test_is_ddp_requested_false(self, monkeypatch):
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        assert is_ddp_requested() is False

    def test_is_ddp_requested_true(self, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        assert is_ddp_requested() is True

    def test_is_ddp_initialized_false(self):
        # In test environment, DDP should not be initialized
        assert is_ddp_initialized() is False

    def test_get_dist_info_no_ddp(self, monkeypatch):
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        ddp, rank, local_rank, world_size = get_dist_info()
        assert ddp is False
        assert rank == 0
        assert local_rank == 0
        assert world_size == 1


class TestAutodetectDeviceType:
    def test_returns_valid_type(self):
        dt = autodetect_device_type()
        assert dt in ("cuda", "mps", "cpu")

    def test_cpu_when_no_cuda(self, monkeypatch):
        # On CI/test machines without GPU, should return cpu
        if not torch.cuda.is_available() and not torch.backends.mps.is_available():
            assert autodetect_device_type() == "cpu"


class TestDummyWandb:
    def test_log_noop(self):
        w = DummyWandb()
        w.log({"loss": 0.5}, step=1)

    def test_finish_noop(self):
        w = DummyWandb()
        w.finish()


class TestGetPeakFlops:
    def test_h100(self):
        assert get_peak_flops("NVIDIA H100 80GB HBM3") == 989e12

    def test_h100_pcie(self):
        assert get_peak_flops("NVIDIA H100 PCIe") == 756e12

    def test_a100(self):
        assert get_peak_flops("NVIDIA A100-SXM4-80GB") == 312e12

    def test_4090(self):
        assert get_peak_flops("NVIDIA GeForce RTX 4090") == 165.2e12

    def test_unknown_gpu(self):
        result = get_peak_flops("Unknown GPU XYZ 9999")
        assert result == float('inf')

    def test_h200(self):
        assert get_peak_flops("NVIDIA H200") == 989e12

    def test_b200(self):
        assert get_peak_flops("NVIDIA B200") == 2.25e15

    def test_mi300x(self):
        assert get_peak_flops("AMD Instinct MI300X") == 1.3074e15

    def test_l40s(self):
        assert get_peak_flops("NVIDIA L40S") == 362e12


class TestColoredFormatter:
    def test_format_info(self):
        import logging
        formatter = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name='test', level=logging.INFO,
            pathname='', lineno=0, msg='Test 100 GB message',
            args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "Test" in output
        assert "message" in output

    def test_format_error(self):
        import logging
        formatter = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name='test', level=logging.ERROR,
            pathname='', lineno=0, msg='Something failed',
            args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "Something failed" in output

    def test_format_debug(self):
        import logging
        formatter = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord(
            name='test', level=logging.DEBUG,
            pathname='', lineno=0, msg='Debug info',
            args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "Debug info" in output
