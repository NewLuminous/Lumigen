from __future__ import annotations

import re
import typing as t

from pyhocon import ConfigTree, HOCONConverter, UndefinedKey


_HOCON_FORBIDDEN_KEY_CHARS = re.compile(r'[\$"{}\[\]:=,+#`^?!@*&\\\s]|//')


def _format_hocon_key(key: t.Any) -> str:
    key_str = str(key)
    if not key_str or _HOCON_FORBIDDEN_KEY_CHARS.search(key_str):
        return f'"{HOCONConverter._escape_string(key_str)}"'
    return key_str


class UnparsedKeyConfigTree(ConfigTree):
    def put(self, key, value, append=False):
        self._put([key], value, append)

    def get(self, key, default=UndefinedKey):
        return self._get([key], 0, default)

    def __contains__(self, item):
        return super(ConfigTree, self).__contains__(item)

    def pop(self, key, default=UndefinedKey):
        if default is not UndefinedKey and key not in self:
            return default
        value = self.get(key, UndefinedKey)
        self.__delitem__(key)
        return value


def dumps(value: t.Dict, compact: bool=False, indent: int=2, level: int=0) -> str:
    root = build_tree(value, quote_keys=True)
    hocon_str = HOCONConverter.to_hocon(root, compact=compact, indent=indent, level=level)
    
    return hocon_str


def _build_value(value: t.Any, depth: int, quote_keys: bool = False) -> t.Any:
    if isinstance(value, dict):
        return build_tree(value, depth=depth, quote_keys=quote_keys)
    if isinstance(value, list):
        return [_build_value(element, depth=depth, quote_keys=quote_keys) for element in value]
    return value


def build_tree(obj: t.Dict, depth: int=-1, quote_keys: bool = False):
    if depth == 0:
        if quote_keys:
            return UnparsedKeyConfigTree({_format_hocon_key(k): v for k, v in obj.items()})
        return UnparsedKeyConfigTree(obj)

    root = UnparsedKeyConfigTree()
    for k, v in obj.items():
        out_key = _format_hocon_key(k) if quote_keys else k
        if isinstance(v, dict):
            root.put(out_key, build_tree(v, depth=depth-1, quote_keys=quote_keys))
        elif isinstance(v, list):
            root.put(out_key, [_build_value(element, depth=depth-1, quote_keys=quote_keys) for element in v])
        else:
            root.put(out_key, v)

    return root