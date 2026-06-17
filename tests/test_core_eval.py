"""
Tests for nanochat/core_eval.py - CORE evaluation utilities.

Run: python -m pytest tests/test_core_eval.py -v
"""
import torch
import pytest
from nanochat.core_eval import (
    render_prompts_mc,
    render_prompts_schema,
    render_prompts_lm,
    find_common_length,
    stack_sequences,
)


class TestRenderPromptsMC:
    def test_basic_no_fewshot(self):
        item = {
            "query": "What is 2+2?",
            "choices": ["3", "4", "5"],
            "gold": 1,
        }
        prompts = render_prompts_mc(item, " Answer:")
        assert len(prompts) == 3
        assert "What is 2+2?" in prompts[0]
        assert "3" in prompts[0]
        assert "4" in prompts[1]
        assert "5" in prompts[2]
        # Each prompt ends with the corresponding choice
        assert prompts[0].endswith("3")
        assert prompts[1].endswith("4")
        assert prompts[2].endswith("5")

    def test_with_fewshot(self):
        item = {
            "query": "Capital of France?",
            "choices": ["Berlin", "Paris"],
            "gold": 1,
        }
        fewshot = [{
            "query": "Capital of Germany?",
            "choices": ["Berlin", "Paris"],
            "gold": 0,
        }]
        prompts = render_prompts_mc(item, " ", fewshot_examples=fewshot)
        assert len(prompts) == 2
        # Fewshot example should appear in the prompt
        assert "Capital of Germany?" in prompts[0]
        assert "Berlin" in prompts[0]

    def test_single_choice(self):
        item = {"query": "Q?", "choices": ["A"], "gold": 0}
        prompts = render_prompts_mc(item, ": ")
        assert len(prompts) == 1


class TestRenderPromptsSchema:
    def test_basic_no_fewshot(self):
        item = {
            "context_options": ["The cat sat on the mat", "The dog ran in the park"],
            "continuation": "It was happy.",
            "gold": 0,
        }
        prompts = render_prompts_schema(item, " ")
        assert len(prompts) == 2
        assert "The cat sat on the mat" in prompts[0]
        assert "The dog ran in the park" in prompts[1]
        assert "It was happy." in prompts[0]
        assert "It was happy." in prompts[1]

    def test_with_fewshot(self):
        item = {
            "context_options": ["ctx1", "ctx2"],
            "continuation": "cont",
            "gold": 0,
        }
        fewshot = [{
            "context_options": ["fewctx1", "fewctx2"],
            "continuation": "fewcont",
            "gold": 1,
        }]
        prompts = render_prompts_schema(item, " -> ", fewshot_examples=fewshot)
        assert len(prompts) == 2
        # Fewshot uses its gold context
        assert "fewctx2" in prompts[0]


class TestRenderPromptsLM:
    def test_basic(self):
        item = {
            "context": "The sky is",
            "continuation": " blue",
        }
        prompts = render_prompts_lm(item, "")
        assert len(prompts) == 2
        prompt_without, prompt_with = prompts
        assert prompt_without == "The sky is"
        assert prompt_with == "The sky is blue"

    def test_with_delimiter(self):
        item = {"context": "Context", "continuation": " end"}
        prompts = render_prompts_lm(item, " => ")
        prompt_without, prompt_with = prompts
        assert " => " in prompt_with

    def test_context_trailing_whitespace_stripped(self):
        item = {"context": "Hello   ", "continuation": " world"}
        prompts = render_prompts_lm(item, "")
        prompt_without, _ = prompts
        assert not prompt_without.endswith(" ")


class TestFindCommonLength:
    def test_common_prefix(self):
        seqs = [[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 6]]
        assert find_common_length(seqs, direction='left') == 3

    def test_common_suffix(self):
        seqs = [[10, 20, 3, 4, 5], [30, 40, 3, 4, 5], [50, 60, 3, 4, 5]]
        assert find_common_length(seqs, direction='right') == 3

    def test_no_common_prefix(self):
        seqs = [[1, 2], [3, 4]]
        assert find_common_length(seqs, direction='left') == 0

    def test_no_common_suffix(self):
        seqs = [[1, 2], [3, 4]]
        assert find_common_length(seqs, direction='right') == 0

    def test_identical_sequences(self):
        seqs = [[1, 2, 3], [1, 2, 3]]
        assert find_common_length(seqs, direction='left') == 3
        assert find_common_length(seqs, direction='right') == 3

    def test_single_element(self):
        seqs = [[5]]
        assert find_common_length(seqs, direction='left') == 1

    def test_different_lengths(self):
        seqs = [[1, 2, 3], [1, 2]]
        assert find_common_length(seqs, direction='left') == 2


class TestStackSequences:
    def test_same_length(self):
        tokens = [[1, 2, 3], [4, 5, 6]]
        result = stack_sequences(tokens, pad_token_id=0)
        assert result.shape == (2, 3)
        assert result[0].tolist() == [1, 2, 3]
        assert result[1].tolist() == [4, 5, 6]

    def test_different_lengths_padded(self):
        tokens = [[1, 2], [3, 4, 5, 6]]
        result = stack_sequences(tokens, pad_token_id=0)
        assert result.shape == (2, 4)
        assert result[0].tolist() == [1, 2, 0, 0]
        assert result[1].tolist() == [3, 4, 5, 6]

    def test_custom_pad_token(self):
        tokens = [[1], [2, 3]]
        result = stack_sequences(tokens, pad_token_id=99)
        assert result[0].tolist() == [1, 99]

    def test_single_sequence(self):
        tokens = [[10, 20, 30]]
        result = stack_sequences(tokens, pad_token_id=0)
        assert result.shape == (1, 3)
        assert result[0].tolist() == [10, 20, 30]

    def test_empty_sequences(self):
        tokens = [[], [1]]
        result = stack_sequences(tokens, pad_token_id=0)
        assert result.shape == (2, 1)
        assert result[0].tolist() == [0]
        assert result[1].tolist() == [1]
