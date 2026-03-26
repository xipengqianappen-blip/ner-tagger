"""Test for model dimension fix (Bug #1).

验证修复：src/model.py 中分类器的输入维度应该与 BERT 输出维度匹配。
修复前：self.classifier = nn.Linear(self.config.hidden_size * 2, num_labels)
修复后：self.classifier = nn.Linear(self.config.hidden_size, num_labels)
"""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import NERModel
from dataset import NUM_TAGS


def get_cached_model():
    """获取模型，如果缓存中不存在则跳过测试。"""
    try:
        # 尝试从缓存加载
        model = NERModel(
            model_name="prajjwal1/bert-tiny",
            num_labels=NUM_TAGS,
            dropout=0.1,
        )
        return model
    except Exception as e:
        pytest.skip(f"无法加载模型（缓存问题）: {e}")


def test_model_forward_pass():
    """测试模型前向传播不会崩溃（维度匹配）。"""
    model = get_cached_model()
    model.eval()

    batch_size = 2
    seq_len = 16

    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    labels = torch.randint(0, NUM_TAGS, (batch_size, seq_len))

    # 修复前会抛出：RuntimeError: mat1 and mat2 shapes cannot be multiplied
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    assert "logits" in outputs
    assert outputs["logits"].shape == (batch_size, seq_len, NUM_TAGS)
    assert "loss" in outputs
    assert outputs["loss"].item() >= 0  # 损失应该是非负数


def test_classifier_input_dimension():
    """测试分类器的输入维度与 BERT 隐藏层维度匹配。"""
    model = get_cached_model()

    # 分类器的输入维度应该等于 BERT 的 hidden_size
    expected_in_features = model.config.hidden_size
    actual_in_features = model.classifier.in_features

    assert actual_in_features == expected_in_features, (
        f"分类器输入维度不匹配: "
        f"期望 {expected_in_features}, 实际 {actual_in_features}"
    )


def test_model_output_without_labels():
    """测试模型在没有 labels 时也能正常工作。"""
    model = get_cached_model()
    model.eval()

    batch_size = 1
    seq_len = 10

    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    assert "logits" in outputs
    assert "loss" not in outputs  # 没有 labels 时不应该返回 loss


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
