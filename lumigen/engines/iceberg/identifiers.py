from __future__ import annotations
import typing as t

if t.TYPE_CHECKING:
    from pyiceberg.catalog import Catalog


def strip_catalog_prefix(
    catalog: Catalog,
    identifier: str,
    *,
    lowercase: bool = False,
    is_namespace: bool = False,
) -> str:
    """Strips redundant leading catalog name when it is not a real multi-part namespace."""
    if "." not in identifier:
        return identifier
    parts = identifier.split(".")
    if is_namespace:
        if len(parts) < 2:
            return identifier
    elif len(parts) <= 2:
        return identifier
    cat_name = getattr(catalog, "name", None)
    if not cat_name:
        return identifier
    matches = (
        parts[0].lower() == cat_name.lower()
        if lowercase
        else parts[0] == cat_name
    )
    if not matches:
        return identifier
    ns_tuple = tuple(parts) if is_namespace else tuple(parts[:-1])
    is_real_namespace = False
    try:
        is_real_namespace = catalog.namespace_exists(ns_tuple)
    except Exception:
        pass
    return ".".join(parts[1:]) if not is_real_namespace else identifier


def iter_case_fallback_ids(identifier: str, lowercase_identifiers: bool) -> t.Iterator[str]:
    """Yields exact identifier, then preserved-namespace lower-leaf, then full lowercase when case-sensitive."""
    yield identifier
    if not lowercase_identifiers:
        seen = {identifier}
        if "." in identifier:
            ns, leaf = identifier.rsplit(".", 1)
            leaf_low = f"{ns}.{leaf.lower()}"
            if leaf_low not in seen:
                seen.add(leaf_low)
                yield leaf_low
        full_low = identifier.lower()
        if full_low not in seen:
            yield full_low
