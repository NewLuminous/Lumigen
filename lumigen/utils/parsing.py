from __future__ import annotations
import typing as t
import re


def extract_params(string: str) -> t.List[str]:
    pairs = {"<": ">", "{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())
    start_idx = None
    for idx, ch in enumerate(string):
        if ch in pairs:
            start_idx = idx
            break
    if start_idx is None:
        return []

    stack = [pairs[string[start_idx]]]
    end_idx = None
    items: t.List[str] = []
    part_start = start_idx + 1
    for idx in range(start_idx + 1, len(string)):
        ch = string[idx]
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or ch != stack[-1]:
                return []
            stack.pop()
            if not stack:
                end_idx = idx
                part = string[part_start:idx].strip()
                if part:
                    items.append(part)
                break
        elif ch == "," and len(stack) == 1:
            part = string[part_start:idx].strip()
            if part:
                items.append(part)
            part_start = idx + 1

    if end_idx is None:
        return []
    return items

def extract_name_wo_params(string: str) -> str:
    match = re.match(r'^(.*?)([<{(\[])', string)
    if match:
        return match.group(1).strip()
    return string.strip()