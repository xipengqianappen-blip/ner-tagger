"""Test for evaluation decoding fix (Bug #3).

验证修复：src/evaluate.py 中 decode_predictions 的过滤条件。
修复前：if attention_mask[i][j] == 1
修复后：if labels[i][j] != IGNORE_INDEX
"""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluate import decode_predictions
from dataset import TAG2ID, ID2TAG, IGNORE_INDEX, NUM_TAGS


def test_decode_predictions_no_keyerror():
    """测试解码时不会因为 KeyError 崩溃。"""
    batch_size = 1
    seq_len = 10

    # 创建模拟的 logits 和 labels
    logits = torch.randn(batch_size, seq_len, NUM_TAGS)
    labels = torch.full((batch_size, seq_len), IGNORE_INDEX, dtype=torch.long)

    # 设置一些有效标签（模拟真实标签）
    labels[0, 2] = TAG2ID["B-PER"]
    labels[0, 3] = TAG2ID["I-PER"]
    labels[0, 5] = TAG2ID["B-ORG"]

    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    # [CLS] 和 [SEP] 的 attention_mask 也是 1，但 labels 是 IGNORE_INDEX

    # 修复前会抛出 KeyError: -100
    pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)

    assert len(pred_tags) == batch_size
    assert len(true_tags) == batch_size
    # 只应该返回有效标签对应的结果
    assert len(true_tags[0]) == 3  # 只有 3 个有效标签位置


def test_decode_predictions_excludes_special_tokens():
    """测试解码时排除特殊 token（如 [CLS], [SEP]）。"""
    batch_size = 1
    seq_len = 8

    logits = torch.randn(batch_size, seq_len, NUM_TAGS)

    # 模拟真实情况：[CLS] token [token] ... [SEP] [PAD] ...
    labels = torch.full((batch_size, seq_len), IGNORE_INDEX, dtype=torch.long)
    labels[0, 1] = TAG2ID["B-PER"]  # 第一个真实 token
    labels[0, 2] = TAG2ID["I-PER"]
    labels[0, 3] = TAG2ID["O"]
    labels[0, 4] = TAG2ID["B-LOC"]
    # 位置 5 是 [SEP]，labels 是 IGNORE_INDEX
    # 位置 6, 7 是 [PAD]，labels 是 IGNORE_INDEX

    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)

    pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)

    # 只应该包含 4 个有效标签对应的预测
    assert len(true_tags[0]) == 4
    assert len(pred_tags[0]) == 4

    # 验证标签值正确
    assert true_tags[0][0] == "B-PER"
    assert true_tags[0][1] == "I-PER"
    assert true_tags[0][2] == "O"
    assert true_tags[0][3] == "B-LOC"


def test_decode_predictions_with_subwords():
    """测试包含子词的情况（子词标签为 IGNORE_INDEX）。"""
    batch_size = 1
    seq_len = 6

    logits = torch.randn(batch_size, seq_len, NUM_TAGS)

    # 模拟：word1 被拆分为 2 个子词
    labels = torch.full((batch_size, seq_len), IGNORE_INDEX, dtype=torch.long)
    labels[0, 1] = TAG2ID["B-PER"]   # word1 的第一个子词
    labels[0, 2] = IGNORE_INDEX       # word1 的第二个子词（应该被忽略）
    labels[0, 3] = TAG2ID["O"]       # word2
    labels[0, 4] = TAG2ID["B-LOC"]   # word3

    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

    pred_tags, true_tags = decode_predictions(logits, labels, attention_mask)

    # 只应该包含 3 个有效标签（排除了子词的第二个片段）
    assert len(true_tags[0]) == 3
    assert true_tags[0][0] == "B-PER"
    assert true_tags[0][1] == "O"
    assert true_tags[0][2] == "B-LOC"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
