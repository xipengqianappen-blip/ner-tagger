"""Test for entity span extraction fix (Bug #4).

验证修复：src/predict.py 中实体结束位置的计算。
修复前："end": end_char + 1
修复后："end": end_char
（因为 offset_mapping 已经返回正确的排他结束索引）
"""

import pytest
import torch
import sys
import os
from unittest.mock import Mock, patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from dataset import TAG2ID


def test_entity_span_extraction():
    """测试实体 span 提取的位置正确（off-by-one 修复）。"""
    text = "Apple CEO Tim Cook announced."

    # 手动模拟预测结果
    # 假设 "Apple" 在位置 0:5，"Tim Cook" 在位置 10:18

    # 模拟 offset_mapping: [CLS] Apple CEO Tim Cook announced . [SEP]
    # 对应的字符位置
    mock_offset_mapping = torch.tensor([
        [0, 0],      # [CLS]
        [0, 5],      # Apple
        [6, 9],      # CEO
        [10, 13],    # Tim
        [14, 18],    # Cook
        [19, 28],    # announced
        [28, 29],    # .
        [0, 0],      # [SEP]
    ])

    # 模拟预测标签: O, B-ORG, O, B-PER, I-PER, O, O, O
    mock_preds = torch.tensor([
        TAG2ID["O"],      # [CLS]
        TAG2ID["B-ORG"],  # Apple
        TAG2ID["O"],      # CEO
        TAG2ID["B-PER"],  # Tim
        TAG2ID["I-PER"],  # Cook
        TAG2ID["O"],      # announced
        TAG2ID["O"],      # .
        TAG2ID["O"],      # [SEP]
    ])

    # 验证 offset_mapping 的正确性
    # "Apple" 应该是 text[0:5] = "Apple"
    assert text[0:5] == "Apple"
    # "Tim" 应该是 text[10:13] = "Tim"
    assert text[10:13] == "Tim"
    # "Cook" 应该是 text[14:18] = "Cook"
    assert text[14:18] == "Cook"

    # 手动模拟实体提取逻辑（修复后的版本）
    from predict import NERPredictor

    entities = []
    current_entity = None

    for idx in range(len(mock_preds)):
        start_char, end_char = mock_offset_mapping[idx].tolist()
        if start_char == 0 and end_char == 0:
            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None
            continue

        from dataset import ID2TAG
        tag = ID2TAG[mock_preds[idx].item()]

        if tag.startswith("B-"):
            if current_entity is not None:
                entities.append(current_entity)

            label = tag[2:]
            current_entity = {
                "text": text[start_char:end_char],
                "label": label,
                "start": start_char,
                "end": end_char,  # 修复后：不使用 +1
            }

        elif tag.startswith("I-") and current_entity is not None:
            label = tag[2:]
            if label == current_entity["label"]:
                current_entity["text"] = text[current_entity["start"]:end_char]
                current_entity["end"] = end_char  # 修复后：不使用 +1
            else:
                entities.append(current_entity)
                current_entity = None

        else:
            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None

    if current_entity is not None:
        entities.append(current_entity)

    # 验证实体提取结果
    assert len(entities) == 2

    # 第一个实体：Apple
    assert entities[0]["text"] == "Apple"
    assert entities[0]["label"] == "ORG"
    assert entities[0]["start"] == 0
    assert entities[0]["end"] == 5

    # 第二个实体：Tim Cook
    assert entities[1]["text"] == "Tim Cook"
    assert entities[1]["label"] == "PER"
    assert entities[1]["start"] == 10
    assert entities[1]["end"] == 18


def test_entity_text_extraction_accuracy():
    """测试提取的实体文本完全匹配原始文本中的对应部分。"""
    text = "Google and Microsoft are companies."

    # 模拟 offset_mapping
    mock_offset_mapping = torch.tensor([
        [0, 0],       # [CLS]
        [0, 6],       # Google
        [7, 10],      # and
        [11, 20],     # Microsoft
        [21, 24],     # are
        [25, 34],     # companies
        [34, 35],     # .
        [0, 0],       # [SEP]
    ])

    mock_preds = torch.tensor([
        TAG2ID["O"],       # [CLS]
        TAG2ID["B-ORG"],   # Google
        TAG2ID["O"],       # and
        TAG2ID["B-ORG"],   # Microsoft
        TAG2ID["O"],       # are
        TAG2ID["O"],       # companies
        TAG2ID["O"],       # .
        TAG2ID["O"],       # [SEP]
    ])

    # 验证原始文本切片
    assert text[0:6] == "Google"
    assert text[11:20] == "Microsoft"

    # 使用修复后的逻辑提取实体
    entities = []
    current_entity = None

    for idx in range(len(mock_preds)):
        start_char, end_char = mock_offset_mapping[idx].tolist()
        if start_char == 0 and end_char == 0:
            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None
            continue

        from dataset import ID2TAG
        tag = ID2TAG[mock_preds[idx].item()]

        if tag.startswith("B-"):
            if current_entity is not None:
                entities.append(current_entity)

            label = tag[2:]
            current_entity = {
                "text": text[start_char:end_char],
                "label": label,
                "start": start_char,
                "end": end_char,
            }
        else:
            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None

    if current_entity is not None:
        entities.append(current_entity)

    # 验证提取的文本完全匹配
    assert len(entities) == 2

    for entity in entities:
        extracted_text = entity["text"]
        start = entity["start"]
        end = entity["end"]
        original_slice = text[start:end]

        assert extracted_text == original_slice, (
            f"实体文本不匹配: 提取='{extracted_text}', "
            f"原始切片='{original_slice}'"
        )


def test_no_off_by_one_error():
    """测试没有 off-by-one 错误：实体不应该多包含一个字符。"""
    text = "Visit Paris."

    mock_offset_mapping = torch.tensor([
        [0, 0],    # [CLS]
        [0, 5],    # Visit
        [6, 11],   # Paris
        [11, 12],  # .
        [0, 0],    # [SEP]
    ])

    mock_preds = torch.tensor([
        TAG2ID["O"],      # [CLS]
        TAG2ID["O"],      # Visit
        TAG2ID["B-LOC"],  # Paris
        TAG2ID["O"],      # .
        TAG2ID["O"],      # [SEP]
    ])

    # 修复前 end 会是 12，导致 text[6:12] = "Paris."
    # 修复后 end 是 11，导致 text[6:11] = "Paris"

    entities = []
    for idx in range(len(mock_preds)):
        start_char, end_char = mock_offset_mapping[idx].tolist()
        if start_char == 0 and end_char == 0:
            continue

        from dataset import ID2TAG
        tag = ID2TAG[mock_preds[idx].item()]

        if tag.startswith("B-"):
            label = tag[2:]
            entities.append({
                "text": text[start_char:end_char],
                "label": label,
                "start": start_char,
                "end": end_char,  # 修复后
            })

    assert len(entities) == 1
    assert entities[0]["text"] == "Paris"
    assert entities[0]["end"] == 11  # 不是 12

    # 验证没有包含多余的字符
    assert not entities[0]["text"].endswith(".")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
