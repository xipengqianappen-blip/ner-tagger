"""Test for subword label alignment fix (Bug #2).

验证修复：src/dataset.py 中子词标签对齐逻辑。
修复前：后续子词使用与第一个子词相同的标签
修复后：后续子词使用 IGNORE_INDEX (-100)
"""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dataset import NERDataset, TAG2ID, IGNORE_INDEX
from transformers import AutoTokenizer


def get_cached_tokenizer():
    """获取 tokenizer，如果缓存中不存在则跳过测试。"""
    try:
        # 尝试从缓存加载
        tokenizer = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny", local_files_only=True)
        return tokenizer
    except Exception:
        try:
            # 尝试在线加载（如果网络可用）
            tokenizer = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
            return tokenizer
        except Exception as e:
            pytest.skip(f"无法加载 tokenizer（网络或缓存问题）: {e}")


def create_test_sentences():
    """创建测试数据，包含会被拆分为子词的词。"""
    # "unhappiness" 会被拆分为 ["un", "##happiness"] 或类似子词
    # "Apple" 可能保持为一个 token
    return [
        (["Apple", "CEO", "Tim", "Cook", "announced", "unhappiness"],
         ["B-ORG", "O", "B-PER", "I-PER", "O", "O"]),
    ]


def test_subword_label_alignment():
    """测试子词标签对齐：后续子词应该被标记为 IGNORE_INDEX。"""
    tokenizer = get_cached_tokenizer()
    sentences = create_test_sentences()
    dataset = NERDataset(sentences, tokenizer, max_length=32)

    sample = dataset[0]
    labels = sample["labels"].tolist()

    # 获取 word_ids 来理解对齐关系
    tokens, tags = sentences[0]
    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        max_length=32,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    word_ids = encoding.word_ids(batch_index=0)

    # 检查每个位置的标签
    previous_word_id = None
    for idx, word_id in enumerate(word_ids):
        if word_id is None:
            # 特殊 token 应该是 IGNORE_INDEX
            assert labels[idx] == IGNORE_INDEX, f"位置 {idx} 的特殊 token 标签应该是 IGNORE_INDEX"
        elif word_id != previous_word_id:
            # 第一个子词应该有有效标签
            expected_tag_id = TAG2ID[tags[word_id]]
            assert labels[idx] == expected_tag_id, f"位置 {idx} 的第一个子词标签不匹配"
        else:
            # 后续子词应该是 IGNORE_INDEX
            assert labels[idx] == IGNORE_INDEX, (
                f"位置 {idx} 的后续子词标签应该是 IGNORE_INDEX, "
                f"但实际是 {labels[idx]}"
            )
        previous_word_id = word_id


def test_ignore_index_for_loss():
    """测试 IGNORE_INDEX 能被 CrossEntropyLoss 正确忽略。"""
    import torch.nn as nn

    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    # 模拟 logits 和 labels
    logits = torch.randn(2, 10, 9)  # batch=2, seq_len=10, num_tags=9
    labels = torch.randint(0, 9, (2, 10))

    # 将某些位置设为 IGNORE_INDEX
    labels[0, 3] = IGNORE_INDEX
    labels[0, 4] = IGNORE_INDEX
    labels[1, 7] = IGNORE_INDEX

    # 应该能正常计算损失，不会崩溃
    loss = loss_fn(logits.view(-1, 9), labels.view(-1))
    assert loss.item() >= 0


def test_no_duplicate_training_signal():
    """测试同一个词不会产生多个训练信号。"""
    tokenizer = get_cached_tokenizer()

    # 使用一个肯定会被拆分的词
    sentences = [
        (["uncharacteristically"], ["O"]),  # 长词会被拆分为多个子词
    ]

    dataset = NERDataset(sentences, tokenizer, max_length=32)
    sample = dataset[0]
    labels = sample["labels"]

    # 计算有效标签的数量（非 IGNORE_INDEX）
    valid_labels = (labels != IGNORE_INDEX).sum().item()

    # 只有一个词，所以应该只有一个有效标签
    # 即使这个词被拆分为多个子词
    assert valid_labels == 1, (
        f"一个词应该只产生一个训练信号，"
        f"但发现了 {valid_labels} 个有效标签"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
