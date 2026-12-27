from __future__ import annotations
import typing as t


_BRACKET_PAIRS = {"<": ">", "{": "}", "(": ")", "[": "]"}
_CLOSING_BRACKETS = set(_BRACKET_PAIRS.values())
_QUOTE_CHARS = {"'", '"', "`"}


def _find_first_open_bracket(string: str) -> t.Optional[int]:
    n = len(string)
    in_quote: t.Optional[str] = None
    idx = 0
    while idx < n:
        ch = string[idx]
        if in_quote is not None:
            if ch == "\\" and in_quote != "`":
                idx += 2
                continue
            if ch == in_quote:
                if idx + 1 < n and string[idx + 1] == in_quote:
                    idx += 2
                    continue
                in_quote = None
        elif ch in _QUOTE_CHARS:
            in_quote = ch
        elif ch in _BRACKET_PAIRS:
            return idx
        idx += 1
    return None


def extract_params(string: str) -> t.List[str]:
    n = len(string)
    start_idx = _find_first_open_bracket(string)
    if start_idx is None:
        return []

    stack = [_BRACKET_PAIRS[string[start_idx]]]
    end_idx = None
    items: t.List[str] = []
    part_start = start_idx + 1
    in_quote: t.Optional[str] = None
    idx = start_idx + 1
    while idx < n:
        ch = string[idx]
        if in_quote is not None:
            if ch == "\\" and in_quote != "`":
                idx += 2
                continue
            if ch == in_quote:
                if idx + 1 < n and string[idx + 1] == in_quote:
                    idx += 2
                    continue
                in_quote = None
        elif ch in _QUOTE_CHARS:
            in_quote = ch
        elif ch in _BRACKET_PAIRS:
            stack.append(_BRACKET_PAIRS[ch])
        elif ch in _CLOSING_BRACKETS:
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
        idx += 1

    if end_idx is None:
        return []
    return items

def extract_name_wo_params(string: str) -> str:
    n = len(string)
    pos = 0
    parts: t.List[str] = []

    while pos < n:
        rel_start = _find_first_open_bracket(string[pos:])
        if rel_start is None:
            tail = string[pos:].strip()
            if tail:
                parts.append(tail)
            break

        start_idx = pos + rel_start
        prefix = string[pos:start_idx].strip()
        if prefix:
            parts.append(prefix)

        stack = [_BRACKET_PAIRS[string[start_idx]]]
        end_idx: t.Optional[int] = None
        in_quote: t.Optional[str] = None
        idx = start_idx + 1
        while idx < n:
            ch = string[idx]
            if in_quote is not None:
                if ch == "\\" and in_quote != "`":
                    idx += 2
                    continue
                if ch == in_quote:
                    if idx + 1 < n and string[idx + 1] == in_quote:
                        idx += 2
                        continue
                    in_quote = None
            elif ch in _QUOTE_CHARS:
                in_quote = ch
            elif ch in _BRACKET_PAIRS:
                stack.append(_BRACKET_PAIRS[ch])
            elif ch in _CLOSING_BRACKETS:
                if not stack or ch != stack[-1]:
                    break
                stack.pop()
                if not stack:
                    end_idx = idx
                    break
            idx += 1

        if end_idx is None:
            break
        pos = end_idx + 1

    return " ".join(parts)