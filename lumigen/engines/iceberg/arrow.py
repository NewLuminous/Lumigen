from __future__ import annotations
import os
import tempfile
import typing as t
import binascii
import datetime
from decimal import Decimal
import math
from uuid import UUID
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pyiceberg.schema import Schema
from pyiceberg.types import UUIDType

if t.TYPE_CHECKING:
    from pyiceberg.table import Table as PyIcebergTable

from utils.collections import SQLIdentifierSet

DEFAULT_SPILL_THRESHOLD_BYTES = 128 * 1024 * 1024
TEMP_DIR_PREFIX = "lumigen_"


def make_temp_dir_prefix(label: str) -> str:
    clean = label.strip("_")
    return f"{TEMP_DIR_PREFIX}{clean}_" if clean else TEMP_DIR_PREFIX


def _is_uuid_type(dtype: pa.DataType) -> bool:
    return getattr(dtype, "extension_name", None) == "arrow.uuid"


def _is_binary_like(dtype: pa.DataType) -> bool:
    return (
        pa.types.is_fixed_size_binary(dtype)
        or pa.types.is_binary(dtype)
        or pa.types.is_large_binary(dtype)
        or pa.types.is_binary_view(dtype)
    )


def _parse_uuid_bytes(v: str) -> bytes:
    s = v.strip()
    if len(s) == 36 and s[8] == "-" and s[13] == "-" and s[18] == "-" and s[23] == "-":
        hex_s = f"{s[:8]}{s[9:13]}{s[14:18]}{s[19:23]}{s[24:]}"
        if len(hex_s) == 32 and hex_s.isascii() and hex_s.isalnum():
            return bytes.fromhex(hex_s)
    return UUID(s).bytes


def _format_uuid_bytes(b: bytes) -> str:
    h = b.hex()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _parse_iso_time(val: str) -> datetime.time:
    """Parses an ISO-8601 time string, padding or truncating fractional seconds to microseconds."""
    s = val.strip()
    if ":" not in s:
        raise ValueError(f"Invalid ISO time string (missing ':'): {val!r}")
    if "." in s:
        hhmmss, frac = s.split(".", 1)
        if frac.isdigit():
            s = f"{hhmmss}.{(frac + '000000')[:6]}"
    tm = datetime.time.fromisoformat(s)
    if tm.tzinfo is not None:
        raise ValueError(f"Timezone offsets are not supported for TIME values: {val!r}")
    return tm


def _contains_extension_type(dtype: pa.DataType) -> bool:
    if isinstance(dtype, pa.BaseExtensionType):
        return True
    if pa.types.is_struct(dtype):
        return any(_contains_extension_type(f.type) for f in dtype)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype):
        return _contains_extension_type(dtype.value_type)
    if pa.types.is_map(dtype):
        return _contains_extension_type(dtype.key_type) or _contains_extension_type(dtype.item_type)
    return False


def _storage_type_for_extension(dtype: pa.DataType) -> pa.DataType:
    if isinstance(dtype, pa.BaseExtensionType):
        return _storage_type_for_extension(dtype.storage_type)
    if pa.types.is_struct(dtype):
        return pa.struct([f.with_type(_storage_type_for_extension(f.type)) for f in dtype])
    if pa.types.is_list(dtype):
        return pa.list_(dtype.value_field.with_type(_storage_type_for_extension(dtype.value_type)))
    if pa.types.is_large_list(dtype):
        return pa.large_list(dtype.value_field.with_type(_storage_type_for_extension(dtype.value_type)))
    if pa.types.is_fixed_size_list(dtype):
        return pa.list_(dtype.value_field.with_type(_storage_type_for_extension(dtype.value_type)), dtype.list_size)
    if pa.types.is_map(dtype):
        return pa.map_(
            dtype.key_field.with_type(_storage_type_for_extension(dtype.key_type)),
            dtype.item_field.with_type(_storage_type_for_extension(dtype.item_type)),
        )
    return dtype


def _empty_arrow_array(dtype: pa.DataType) -> pa.Array:
    """Builds an empty Arrow array without triggering PyArrow from_pylist extension errors."""
    if isinstance(dtype, pa.BaseExtensionType):
        return pa.ExtensionArray.from_storage(dtype, _empty_arrow_array(dtype.storage_type))
    if pa.types.is_struct(dtype):
        return pa.StructArray.from_arrays([_empty_arrow_array(f.type) for f in dtype], fields=list(dtype))
    if pa.types.is_list(dtype):
        return pa.ListArray.from_arrays(
            pa.array([0], type=pa.int32()),
            _empty_arrow_array(dtype.value_type),
            type=dtype,
        )
    if pa.types.is_large_list(dtype):
        return pa.LargeListArray.from_arrays(
            pa.array([0], type=pa.int64()),
            _empty_arrow_array(dtype.value_type),
            type=dtype,
        )
    if pa.types.is_fixed_size_list(dtype):
        return pa.FixedSizeListArray.from_arrays(_empty_arrow_array(dtype.value_type), type=dtype)
    if pa.types.is_map(dtype):
        entries = pa.StructArray.from_arrays(
            [_strip_validity_bitmap(_empty_arrow_array(dtype.key_type)), _empty_arrow_array(dtype.item_type)],
            fields=[dtype.key_field, dtype.item_field],
        )
        return pa.Array.from_buffers(
            dtype,
            0,
            [None, pa.array([0], type=pa.int32()).buffers()[1]],
            null_count=0,
            children=[entries],
        )
    if pa.types.is_dictionary(dtype):
        return pa.DictionaryArray.from_arrays(
            _empty_arrow_array(dtype.index_type),
            _empty_arrow_array(dtype.value_type),
            ordered=dtype.ordered,
        )
    return pa.array([], type=dtype)


def empty_arrow_table(schema: pa.Schema) -> pa.Table:
    """Builds an empty Arrow table safely for arbitrary nested and extension schemas."""
    return pa.Table.from_arrays([_empty_arrow_array(f.type) for f in schema], schema=schema)


def _rebase_list_offsets(
    arr: pa.Array,
    *children: pa.Array,
    offset_type: pa.DataType,
) -> t.Tuple[pa.Array, t.List[pa.Array]]:
    """Slices list/map child arrays to `[base:end]` and rebases non-zero offsets."""
    if len(arr) > 0:
        offsets = arr.offsets
        base = offsets[0].as_py()
        end = offsets[-1].as_py()
        sliced = [
            ch.slice(base, end - base) if (base != 0 or end != len(ch)) else ch
            for ch in children
        ]
        if base != 0 or offsets.offset != 0:
            offsets = pc.subtract(offsets, base)
        return offsets.cast(offset_type), sliced
    return pa.array([0], type=offset_type), [ch.slice(0, 0) for ch in children]


def _compact_masked_list_children(
    arr: pa.Array,
    offsets: pa.Array,
    *children: pa.Array,
) -> t.Tuple[pa.Array, t.List[pa.Array]]:
    """Strips underlying child entries for NULL list/map rows so casting ignores masked garbage."""
    if arr.null_count == 0 or len(arr) == 0:
        return offsets, list(children)
    null_mask = arr.is_null()
    starts = offsets[:-1]
    ends = offsets[1:]
    lengths = pc.subtract(ends, starts)
    if not bool(pc.any(pc.and_(null_mask, pc.greater(lengths, 0))).as_py()):
        return offsets, list(children)

    new_lengths = pc.if_else(null_mask, pa.scalar(0, type=offsets.type), lengths)
    new_offsets = pa.concat_arrays([pa.array([0], type=offsets.type), pc.cumulative_sum(new_lengths)])
    keep = pc.and_(pc.invert(null_mask), pc.greater(lengths, 0))
    keep_starts = pc.filter(starts, keep)
    keep_ends = pc.filter(ends, keep)
    n_keep = len(keep_starts)
    if n_keep == 0:
        return new_offsets, [_empty_arrow_array(ch.type) for ch in children]
    if n_keep == 1:
        s0, e0 = keep_starts[0].as_py(), keep_ends[0].as_py()
        return new_offsets, [ch.slice(s0, e0 - s0) for ch in children]

    is_break = pc.not_equal(keep_starts[1:], keep_ends[:-1])
    start_mask = pa.concat_arrays([pa.array([True], type=pa.bool_()), is_break])
    end_mask = pa.concat_arrays([is_break, pa.array([True], type=pa.bool_())])
    valid_runs = list(
        zip(
            pc.filter(keep_starts, start_mask).to_pylist(),
            pc.filter(keep_ends, end_mask).to_pylist(),
        )
    )

    compacted: t.List[pa.Array] = []
    for ch in children:
        if len(valid_runs) == 1:
            s, e = valid_runs[0]
            compacted.append(ch.slice(s, e - s))
        else:
            compacted.append(pa.concat_arrays([ch.slice(s, e - s) for s, e in valid_runs]))
    return new_offsets, compacted


def _unwrap_extension_storage(arr: pa.Array) -> pa.Array:
    if not _contains_extension_type(arr.type):
        return arr
    if isinstance(arr, pa.ExtensionArray):
        return _unwrap_extension_storage(arr.storage)
    mask = arr.is_null() if arr.null_count > 0 else None
    if pa.types.is_struct(arr.type):
        unwrapped_fields = [_unwrap_extension_storage(arr.field(i)) for i in range(arr.type.num_fields)]
        new_fields = [arr.type.field(i).with_type(unwrapped_fields[i].type) for i in range(arr.type.num_fields)]
        return pa.StructArray.from_arrays(unwrapped_fields, fields=new_fields, mask=mask)
    if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        is_large = pa.types.is_large_list(arr.type)
        offsets, (values,) = _rebase_list_offsets(
            arr, arr.values, offset_type=pa.int64() if is_large else pa.int32()
        )
        unwrapped_vals = _unwrap_extension_storage(values)
        val_field = arr.type.value_field.with_type(unwrapped_vals.type)
        if is_large:
            return pa.LargeListArray.from_arrays(offsets, unwrapped_vals, type=pa.large_list(val_field), mask=mask)
        return pa.ListArray.from_arrays(offsets, unwrapped_vals, type=pa.list_(val_field), mask=mask)
    if pa.types.is_fixed_size_list(arr.type):
        list_size = arr.type.list_size
        values = arr.values.slice(arr.offset * list_size, len(arr) * list_size)
        unwrapped_vals = _unwrap_extension_storage(values)
        val_field = arr.type.value_field.with_type(unwrapped_vals.type)
        return pa.FixedSizeListArray.from_arrays(unwrapped_vals, type=pa.list_(val_field, list_size), mask=mask)
    if pa.types.is_map(arr.type):
        offsets, (keys, items) = _rebase_list_offsets(arr, arr.keys, arr.items, offset_type=pa.int32())
        unwrapped_keys = _strip_validity_bitmap(_unwrap_extension_storage(keys))
        unwrapped_items = _unwrap_extension_storage(items)
        key_field = arr.type.key_field.with_type(unwrapped_keys.type)
        item_field = arr.type.item_field.with_type(unwrapped_items.type)
        entries = pa.StructArray.from_arrays([unwrapped_keys, unwrapped_items], fields=[key_field, item_field])
        tmp_list = pa.ListArray.from_arrays(offsets, entries, mask=mask)
        return pa.Array.from_buffers(
            pa.map_(key_field, item_field),
            len(arr),
            tmp_list.buffers()[:2],
            null_count=tmp_list.null_count,
            offset=tmp_list.offset,
            children=[entries],
        )
    return arr


def _rewrap_extension_type(arr: pa.Array, target_type: pa.DataType) -> pa.Array:
    if not _contains_extension_type(target_type):
        return arr
    if isinstance(target_type, pa.BaseExtensionType):
        inner = _rewrap_extension_type(arr, target_type.storage_type)
        return pa.ExtensionArray.from_storage(target_type, inner)
    mask = arr.is_null() if arr.null_count > 0 else None
    if pa.types.is_struct(target_type):
        children = [_rewrap_extension_type(arr.field(i), f.type) for i, f in enumerate(target_type)]
        return pa.StructArray.from_arrays(children, fields=list(target_type), mask=mask)
    if pa.types.is_list(target_type) or pa.types.is_large_list(target_type):
        is_large = pa.types.is_large_list(target_type)
        offsets, (values,) = _rebase_list_offsets(
            arr, arr.values, offset_type=pa.int64() if is_large else pa.int32()
        )
        rewrapped_vals = _rewrap_extension_type(values, target_type.value_type)
        if is_large:
            return pa.LargeListArray.from_arrays(offsets, rewrapped_vals, type=target_type, mask=mask)
        return pa.ListArray.from_arrays(offsets, rewrapped_vals, type=target_type, mask=mask)
    if pa.types.is_fixed_size_list(target_type):
        list_size = target_type.list_size
        values = arr.values.slice(arr.offset * list_size, len(arr) * list_size)
        rewrapped_vals = _rewrap_extension_type(values, target_type.value_type)
        return pa.FixedSizeListArray.from_arrays(rewrapped_vals, type=target_type, mask=mask)
    if pa.types.is_map(target_type):
        offsets, (keys, items) = _rebase_list_offsets(arr, arr.keys, arr.items, offset_type=pa.int32())
        rewrapped_keys = _strip_validity_bitmap(_rewrap_extension_type(keys, target_type.key_type))
        rewrapped_items = _rewrap_extension_type(items, target_type.item_type)
        entries = pa.StructArray.from_arrays(
            [rewrapped_keys, rewrapped_items],
            fields=[target_type.key_field, target_type.item_field],
        )
        tmp_list = pa.ListArray.from_arrays(offsets, entries, mask=mask)
        return pa.Array.from_buffers(
            target_type,
            len(arr),
            tmp_list.buffers()[:2],
            null_count=tmp_list.null_count,
            offset=tmp_list.offset,
            children=[entries],
        )
    return arr


def _if_else_extension_safe(mask: pa.Array, true_arr: pa.Array, false_arr: pa.Array) -> pa.Array:
    target_type = false_arr.type
    if not _contains_extension_type(target_type):
        return pc.if_else(mask, true_arr, false_arr)
    selected = pc.if_else(mask, _unwrap_extension_storage(true_arr), _unwrap_extension_storage(false_arr))
    return _rewrap_extension_type(selected, target_type)


def _apply_null_mask(child: pa.Array, mask: pa.Array) -> pa.Array:
    if _contains_extension_type(child.type):
        null_storage = (
            pa.scalar(None, type=child.type.storage_type)
            if isinstance(child.type, pa.BaseExtensionType) and not pa.types.is_nested(child.type.storage_type)
            else pa.nulls(len(child), type=_storage_type_for_extension(child.type))
        )
        return _rewrap_extension_type(pc.if_else(mask, null_storage, _unwrap_extension_storage(child)), child.type)
    if not pa.types.is_nested(child.type) and not pa.types.is_dictionary(child.type):
        return pc.if_else(mask, pa.scalar(None, type=child.type), child)
    return pc.if_else(mask, pa.nulls(len(child), type=child.type), child)


def _strip_validity_bitmap(arr: pa.Array) -> pa.Array:
    if arr.null_count != 0:
        return arr
    if isinstance(arr, pa.ExtensionArray):
        clean_storage = _strip_validity_bitmap(arr.storage)
        return pa.ExtensionArray.from_storage(arr.type, clean_storage) if clean_storage is not arr.storage else arr
    if pa.types.is_dictionary(arr.type):
        clean_indices = _strip_validity_bitmap(arr.indices)
        return (
            pa.DictionaryArray.from_arrays(clean_indices, arr.dictionary, ordered=arr.type.ordered)
            if clean_indices is not arr.indices
            else arr
        )
    bufs = arr.buffers()
    if not bufs or bufs[0] is None:
        return arr
    if pa.types.is_struct(arr.type):
        children: t.Optional[t.List[pa.Array]] = [arr.field(i) for i in range(arr.type.num_fields)]
        return pa.Array.from_buffers(
            arr.type,
            len(arr),
            [None],
            null_count=0,
            offset=0,
            children=children,
        )
    elif pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type) or pa.types.is_fixed_size_list(arr.type):
        children = [arr.values]
        top_buffers = [None] if pa.types.is_fixed_size_list(arr.type) else [None, bufs[1]]
    elif pa.types.is_map(arr.type):
        children = [arr.values]
        top_buffers = [None, bufs[1]]
    elif pa.types.is_nested(arr.type):
        return arr
    else:
        children = None
        top_buffers = [None, *bufs[1:]]
    return pa.Array.from_buffers(
        arr.type,
        len(arr),
        top_buffers,
        null_count=0,
        offset=arr.offset,
        children=children,
    )


def _placeholder_scalar(dtype: pa.DataType) -> t.Optional[pa.Scalar]:
    if pa.types.is_boolean(dtype):
        return pa.scalar(False, type=dtype)
    if pa.types.is_integer(dtype) or pa.types.is_floating(dtype):
        return pa.scalar(0, type=dtype)
    if pa.types.is_decimal(dtype):
        return pa.scalar(Decimal(0).quantize(Decimal(1).scaleb(-dtype.scale)), type=dtype)
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype):
        return pa.scalar("", type=dtype)
    if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype) or pa.types.is_binary_view(dtype):
        return pa.scalar(b"", type=dtype)
    if pa.types.is_fixed_size_binary(dtype):
        return pa.scalar(b"\x00" * dtype.byte_width, type=dtype)
    if pa.types.is_date(dtype):
        base_t = pa.int64() if pa.types.is_date64(dtype) else pa.int32()
        return pa.scalar(0, type=base_t).cast(dtype)
    if pa.types.is_time(dtype) or pa.types.is_timestamp(dtype):
        base_t = pa.int32() if pa.types.is_time32(dtype) else pa.int64()
        return pa.scalar(0, type=base_t).cast(dtype)
    return None


def _placeholder_array(dtype: pa.DataType, length: int) -> pa.Array:
    if _is_uuid_type(dtype):
        return pa.ExtensionArray.from_storage(
            dtype,
            pa.repeat(pa.scalar(b"\x00" * 16, type=pa.binary(16)), length),
        )
    scalar_val = _placeholder_scalar(dtype)
    if scalar_val is not None:
        return pa.repeat(scalar_val, length)
    if pa.types.is_list(dtype):
        return pa.ListArray.from_arrays(
            pa.repeat(pa.scalar(0, type=pa.int32()), length + 1),
            _placeholder_array(dtype.value_type, 0),
            type=dtype,
        )
    if pa.types.is_large_list(dtype):
        return pa.LargeListArray.from_arrays(
            pa.repeat(pa.scalar(0, type=pa.int64()), length + 1),
            _placeholder_array(dtype.value_type, 0),
            type=dtype,
        )
    if pa.types.is_fixed_size_list(dtype):
        return pa.FixedSizeListArray.from_arrays(
            _placeholder_array(dtype.value_type, length * dtype.list_size),
            type=dtype,
        )
    if pa.types.is_map(dtype):
        empty_keys = _strip_validity_bitmap(_placeholder_array(dtype.key_type, 0))
        empty_items = _placeholder_array(dtype.item_type, 0)
        entries = pa.StructArray.from_arrays([empty_keys, empty_items], fields=[dtype.key_field, dtype.item_field])
        tmp_list = pa.ListArray.from_arrays(pa.repeat(pa.scalar(0, type=pa.int32()), length + 1), entries)
        return pa.Array.from_buffers(
            dtype,
            length,
            tmp_list.buffers()[:2],
            null_count=0,
            children=[entries],
        )
    if pa.types.is_struct(dtype):
        return pa.StructArray.from_arrays(
            [_placeholder_array(f.type, length) for f in dtype],
            fields=list(dtype),
        )
    if pa.types.is_dictionary(dtype):
        return pa.DictionaryArray.from_arrays(
            pa.repeat(pa.scalar(0, type=dtype.index_type), length),
            _placeholder_array(dtype.value_type, 1),
        )
    if isinstance(dtype, pa.BaseExtensionType):
        return pa.ExtensionArray.from_storage(dtype, _placeholder_array(dtype.storage_type, length))
    return pa.nulls(length, type=dtype)


def _has_non_nullable_nested_descendant(dtype: pa.DataType) -> bool:
    """Returns True if dtype is a struct/fixed-size list containing any non-nullable child directly or recursively."""
    if pa.types.is_struct(dtype):
        return any(not f.nullable or _has_non_nullable_nested_descendant(f.type) for f in dtype)
    if pa.types.is_fixed_size_list(dtype):
        return not dtype.value_field.nullable or _has_non_nullable_nested_descendant(dtype.value_type)
    return False


def _nulls_for_type(length: int, target_type: pa.DataType) -> pa.Array:
    if pa.types.is_struct(target_type) and _has_non_nullable_nested_descendant(target_type):
        return pa.StructArray.from_arrays(
            [
                _placeholder_array(f.type, length) if not f.nullable else _nulls_for_type(length, f.type)
                for f in target_type
            ],
            fields=list(target_type),
            mask=pa.repeat(pa.scalar(True, type=pa.bool_()), length),
        )
    if pa.types.is_fixed_size_list(target_type) and _has_non_nullable_nested_descendant(target_type):
        child_placeholder = (
            _placeholder_array(target_type.value_type, length * target_type.list_size)
            if not target_type.value_field.nullable
            else _nulls_for_type(length * target_type.list_size, target_type.value_type)
        )
        return pa.FixedSizeListArray.from_arrays(
            child_placeholder,
            type=target_type,
            mask=pa.repeat(pa.scalar(True, type=pa.bool_()), length),
        )
    return pa.nulls(length, type=target_type)


def _normalize_arrow_type_for_iceberg(dtype: pa.DataType) -> pa.DataType:
    if pa.types.is_dictionary(dtype):
        nt = _normalize_arrow_type_for_iceberg(dtype.value_type)
        return pa.dictionary(dtype.index_type, nt, ordered=dtype.ordered) if nt != dtype.value_type else dtype
    if pa.types.is_uint32(dtype):
        return pa.int64()
    if pa.types.is_timestamp(dtype):
        target_unit = "us" if dtype.unit == "ns" else dtype.unit
        target_tz = "UTC" if dtype.tz is not None else None
        if target_unit != dtype.unit or target_tz != dtype.tz:
            return pa.timestamp(target_unit, tz=target_tz)
    if pa.types.is_time32(dtype) or (pa.types.is_time64(dtype) and dtype.unit == "ns"):
        return pa.time64("us")
    if pa.types.is_date64(dtype):
        return pa.date32()
    if pa.types.is_struct(dtype):
        new_fields = []
        changed = False
        for f in dtype:
            nt = _normalize_arrow_type_for_iceberg(f.type)
            if nt != f.type:
                changed = True
                new_fields.append(f.with_type(nt))
            else:
                new_fields.append(f)
        return pa.struct(new_fields) if changed else dtype
    if pa.types.is_list(dtype):
        vf = dtype.value_field
        nt = _normalize_arrow_type_for_iceberg(vf.type)
        return pa.list_(vf.with_type(nt)) if nt != vf.type else dtype
    if pa.types.is_large_list(dtype):
        vf = dtype.value_field
        nt = _normalize_arrow_type_for_iceberg(vf.type)
        return pa.large_list(vf.with_type(nt)) if nt != vf.type else dtype
    if pa.types.is_fixed_size_list(dtype):
        vf = dtype.value_field
        nt = _normalize_arrow_type_for_iceberg(vf.type)
        return pa.list_(vf.with_type(nt), dtype.list_size) if nt != vf.type else dtype
    if pa.types.is_map(dtype):
        kf = dtype.key_field
        itf = dtype.item_field
        nk = _normalize_arrow_type_for_iceberg(kf.type)
        ni = _normalize_arrow_type_for_iceberg(itf.type)
        if nk != kf.type or ni != itf.type:
            return pa.map_(kf.with_type(nk), itf.with_type(ni))
        return dtype
    return dtype


def normalize_arrow_schema_for_iceberg(pa_schema: pa.Schema) -> pa.Schema:
    new_fields = []
    changed = False
    for f in pa_schema:
        nt = _normalize_arrow_type_for_iceberg(f.type)
        if nt != f.type:
            changed = True
            new_fields.append(f.with_type(nt))
        else:
            new_fields.append(f)
    return pa.schema(new_fields, metadata=pa_schema.metadata) if changed else pa_schema


def validate_arrow_schema(
    iceberg_tbl: t.Union[PyIcebergTable, Schema],
    table_name: str,
    pa_df: t.Union[pa.Table, pa.Schema],
    is_positional_insert: bool = False,
) -> None:
    """Fast-fails if the Arrow table or schema is incompatible with the target Iceberg table."""
    iceberg_schema = iceberg_tbl if isinstance(iceberg_tbl, Schema) else iceberg_tbl.schema()
    col_names = list(pa_df.names) if isinstance(pa_df, pa.Schema) else pa_df.column_names
    if is_positional_insert:
        if len(col_names) != len(iceberg_schema.fields):
            raise ValueError(
                f"Fail Fast: INSERT has {len(col_names)} columns, "
                f"but table '{table_name}' has {len(iceberg_schema.fields)} columns."
            )
        return

    iceberg_fields_set = SQLIdentifierSet(f.name for f in iceberg_schema.fields)
    required_fields_set = SQLIdentifierSet(
        f.name
        for f in iceberg_schema.fields
        if f.required and f.write_default is None and f.initial_default is None
    )
    if len({c.lower() for c in col_names}) != len(col_names):
        raise ValueError(
            f"Fail Fast: Duplicate (case-insensitive) column names in input for '{table_name}': {col_names}"
        )

    df_fields_set = SQLIdentifierSet(col_names)
    missing_required = {req_field for req_field in required_fields_set if req_field not in df_fields_set}
    if missing_required:
        raise ValueError(
            f"Fail Fast: Cannot INSERT into '{table_name}'. "
            f"DataFrame is missing required columns: {missing_required}"
        )

    extra_fields = {col for col in col_names if col not in iceberg_fields_set}
    if extra_fields:
        raise ValueError(
            f"Fail Fast: Cannot INSERT into '{table_name}'. "
            f"DataFrame contains extra columns not present in the table schema: {extra_fields}"
        )


def _cast_string_array_to_uuid(arr: pa.Array, target_type: pa.DataType) -> pa.Array:
    str_arr = arr.cast(pa.string()) if pa.types.is_string_view(arr.type) else arr
    trimmed = pc.utf8_trim_whitespace(str_arr)
    valid_pat = pc.match_substring_regex(
        trimmed,
        r"^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{32})$",
    )
    if bool(pc.all(pc.if_else(str_arr.is_null(), True, valid_pat)).as_py()):
        no_dash = pc.replace_substring(trimmed, "-", "")
        filled = pc.fill_null(no_dash, "0" * 32)
        if filled.type != pa.string():
            filled = filled.cast(pa.string())
        data_mv = memoryview(filled.buffers()[2])[filled.offset * 32 : (filled.offset + len(filled)) * 32]
        raw_bytes = binascii.unhexlify(data_mv)
        if arr.null_count > 0:
            vb = arr.is_valid()
            if vb.offset == 0:
                storage = pa.Array.from_buffers(
                    pa.binary(16), len(arr), [vb.buffers()[1], pa.py_buffer(raw_bytes)], null_count=arr.null_count
                )
            else:
                storage_no_null = pa.Array.from_buffers(
                    pa.binary(16), len(arr), [None, pa.py_buffer(raw_bytes)], null_count=0
                )
                storage = pc.if_else(arr.is_null(), pa.scalar(None, type=pa.binary(16)), storage_no_null)
            return pa.ExtensionArray.from_storage(target_type, storage)
        storage = pa.Array.from_buffers(
            pa.binary(16), len(arr), [None, pa.py_buffer(raw_bytes)], null_count=0
        )
        return pa.ExtensionArray.from_storage(target_type, storage)

    storage = pa.array(
        [_parse_uuid_bytes(v) if v is not None else None for v in arr.to_pylist()],
        type=pa.binary(16),
    )
    return pa.ExtensionArray.from_storage(target_type, storage)


def _cast_uuid_array_to_string(arr: pa.Array, target_type: pa.DataType) -> pa.Array:
    if (
        isinstance(arr, pa.ExtensionArray)
        and pa.types.is_fixed_size_binary(arr.storage.type)
        and arr.storage.type.byte_width == 16
    ):
        storage = arr.storage
        raw_mv = memoryview(storage.buffers()[1])[storage.offset * 16 : (storage.offset + len(storage)) * 16]
        hex_bytes = binascii.hexlify(raw_mv)
        hex_arr = pa.Array.from_buffers(pa.binary(32), len(storage), [None, pa.py_buffer(hex_bytes)]).cast(pa.string())
        formatted = pc.binary_join_element_wise(
            pc.utf8_slice_codeunits(hex_arr, 0, 8),
            pc.utf8_slice_codeunits(hex_arr, 8, 12),
            pc.utf8_slice_codeunits(hex_arr, 12, 16),
            pc.utf8_slice_codeunits(hex_arr, 16, 20),
            pc.utf8_slice_codeunits(hex_arr, 20, 32),
            "-",
        )
        if arr.null_count > 0:
            formatted = pc.if_else(arr.is_null(), pa.scalar(None, type=pa.string()), formatted)
        return formatted if target_type == pa.string() else formatted.cast(target_type)
    raw_vals = arr.to_pylist()
    return pa.array(
        [(_format_uuid_bytes(v) if isinstance(v, bytes) else str(v)) if v is not None else None for v in raw_vals],
        type=target_type,
    )


def cast_array_to_type(
    arr: t.Union[pa.Array, pa.ChunkedArray],
    target_type: pa.DataType,
) -> t.Union[pa.Array, pa.ChunkedArray]:
    if arr.type == target_type:
        return arr
    # Cast chunk-by-chunk instead of calling combine_chunks() to avoid peak RAM spikes
    if isinstance(arr, pa.ChunkedArray):
        return pa.chunked_array(
            [cast_array_to_type(chunk, target_type) for chunk in arr.chunks],
            type=target_type,
        )
    if pa.types.is_null(arr.type) or arr.null_count == len(arr):
        return _nulls_for_type(len(arr), target_type)
    if pa.types.is_dictionary(arr.type) and not pa.types.is_dictionary(target_type):
        arr = arr.dictionary_decode()
    if _is_uuid_type(target_type):
        if pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type) or pa.types.is_string_view(arr.type):
            return _cast_string_array_to_uuid(arr, target_type)
        if _is_binary_like(arr.type):
            storage = arr if arr.type == pa.binary(16) else arr.cast(pa.binary(16))
            return pa.ExtensionArray.from_storage(target_type, storage)
    if _is_uuid_type(arr.type) and (
        pa.types.is_string(target_type)
        or pa.types.is_large_string(target_type)
        or pa.types.is_string_view(target_type)
    ):
        return _cast_uuid_array_to_string(arr, target_type)
    if pa.types.is_time(target_type) and (
        pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type) or pa.types.is_string_view(arr.type)
    ):
        return _cast_string_array_to_time(arr, target_type)
    if pa.types.is_timestamp(arr.type) and pa.types.is_timestamp(target_type):
        if arr.type.unit == "ns" and target_type.unit == "us":
            return arr.cast(target_type, safe=False)
    if pa.types.is_time64(arr.type) and pa.types.is_time64(target_type):
        if arr.type.unit == "ns" and target_type.unit == "us":
            return arr.cast(target_type, safe=False)
    if pa.types.is_struct(arr.type) and pa.types.is_struct(target_type):
        src_fields = SQLIdentifierSet(f.name for f in arr.type)
        mask = arr.is_null() if arr.null_count > 0 else None
        child_arrays = []
        for target_field in target_type:
            matched = src_fields.get(target_field.name)
            if matched is not None:
                child = arr.field(matched)
                if mask is not None and not pa.types.is_null(child.type) and child.type != target_field.type:
                    child = _apply_null_mask(child, mask)
                cast_child = cast_array_to_type(child, target_field.type)
                if not target_field.nullable and mask is not None and cast_child.null_count > 0:
                    unmasked_null = bool(pc.any(pc.and_(pc.invert(mask), cast_child.is_null())).as_py())
                    if not unmasked_null:
                        if not _contains_extension_type(target_field.type) and (
                            ps := _placeholder_scalar(target_field.type)
                        ) is not None:
                            cast_child = pc.if_else(mask, ps, cast_child)
                        else:
                            placeholder = _placeholder_array(target_field.type, len(arr))
                            cast_child = _if_else_extension_safe(mask, placeholder, cast_child)
                        cast_child = _strip_validity_bitmap(cast_child)
                child_arrays.append(cast_child)
            else:
                child_arrays.append(_nulls_for_type(len(arr), target_field.type))
        return pa.StructArray.from_arrays(child_arrays, fields=list(target_type), mask=mask)
    if pa.types.is_fixed_size_list(arr.type) and pa.types.is_fixed_size_list(target_type):
        if arr.type.list_size == target_type.list_size:
            list_size = arr.type.list_size
            values = arr.values.slice(arr.offset * list_size, len(arr) * list_size)
            mask = arr.is_null() if arr.null_count > 0 else None
            child_mask: t.Optional[pa.Array] = None
            if mask is not None and list_size > 0 and len(arr) > 0:
                idx = pa.array(np.repeat(np.arange(len(arr), dtype=np.int64), list_size))
                child_mask = pc.take(mask, idx)
                if not pa.types.is_null(values.type):
                    values = _apply_null_mask(values, child_mask)
            cast_values = cast_array_to_type(values, target_type.value_type)
            if not target_type.value_field.nullable and child_mask is not None and cast_values.null_count > 0:
                unmasked_null = bool(pc.any(pc.and_(pc.invert(child_mask), cast_values.is_null())).as_py())
                if not unmasked_null:
                    if not _contains_extension_type(target_type.value_type) and (
                        ps := _placeholder_scalar(target_type.value_type)
                    ) is not None:
                        cast_values = pc.if_else(child_mask, ps, cast_values)
                    else:
                        placeholder = _placeholder_array(target_type.value_type, len(cast_values))
                        cast_values = _if_else_extension_safe(child_mask, placeholder, cast_values)
                    cast_values = _strip_validity_bitmap(cast_values)
            return pa.FixedSizeListArray.from_arrays(cast_values, type=target_type, mask=mask)
    if pa.types.is_fixed_size_list(arr.type) and (
        pa.types.is_list(target_type) or pa.types.is_large_list(target_type)
    ):
        arr = arr.cast(pa.list_(arr.type.value_type))
    if (pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type)) and (
        pa.types.is_list(target_type) or pa.types.is_large_list(target_type)
    ):
        # Rebase non-zero offsets on sliced lists (including leading-empty slices where offsets.offset > 0)
        is_large = pa.types.is_large_list(target_type)
        offsets, (values,) = _rebase_list_offsets(
            arr, arr.values, offset_type=pa.int64() if is_large else pa.int32()
        )
        offsets, (values,) = _compact_masked_list_children(arr, offsets, values)
        cast_values = cast_array_to_type(values, target_type.value_type)
        mask = arr.is_null() if arr.null_count > 0 else None
        if is_large:
            return pa.LargeListArray.from_arrays(offsets, cast_values, type=target_type, mask=mask)
        return pa.ListArray.from_arrays(offsets, cast_values, type=target_type, mask=mask)
    if pa.types.is_map(arr.type) and pa.types.is_map(target_type):
        offsets, (keys, items) = _rebase_list_offsets(arr, arr.keys, arr.items, offset_type=pa.int32())
        offsets, (keys, items) = _compact_masked_list_children(arr, offsets, keys, items)
        cast_keys = cast_array_to_type(keys, target_type.key_type)
        if cast_keys.null_count > 0:
            raise pa.ArrowInvalid("Map array keys array cannot contain nulls.")
        cast_keys = _strip_validity_bitmap(cast_keys)
        cast_items = cast_array_to_type(items, target_type.item_type)
        entries = pa.StructArray.from_arrays(
            [cast_keys, cast_items],
            fields=[target_type.key_field, target_type.item_field],
        )
        mask = arr.is_null() if arr.null_count > 0 else None
        tmp_list = pa.ListArray.from_arrays(offsets, entries, mask=mask)
        return pa.Array.from_buffers(
            target_type,
            len(arr),
            tmp_list.buffers()[:2],
            null_count=tmp_list.null_count,
            offset=tmp_list.offset,
            children=[entries],
        )
    if pa.types.is_integer(arr.type) and pa.types.is_decimal(target_type):
        wide_type = (
            pa.decimal256(76, 0)
            if (pa.types.is_decimal256(target_type) or pa.types.is_uint64(arr.type))
            else pa.decimal128(38, 0)
        )
        return arr.cast(wide_type).cast(target_type)
    return arr.cast(target_type)


def _cast_string_array_to_time(arr: pa.Array, target_type: pa.DataType) -> pa.Array:
    """Vectorized ISO-8601 time string cast with Python fallback for >9 fractional digits."""
    str_arr = arr.cast(pa.string()) if pa.types.is_string_view(arr.type) else arr
    try:
        trimmed = pc.utf8_trim_whitespace(str_arr)
        if bool(pc.any(pc.invert(pc.match_substring(trimmed, ":"))).as_py()):
            raise pa.ArrowInvalid("ISO time strings must include ':' (hour-only values are rejected).")
        joined = pc.binary_join_element_wise(
            pa.scalar("1970-01-01T", type=trimmed.type),
            trimmed,
            pa.scalar("", type=trimmed.type),
        )
        if pa.types.is_time64(target_type):
            ts = joined.cast(pa.timestamp("ns"))
            if target_type.unit == "us":
                return ts.cast(pa.timestamp("us"), safe=False).cast(target_type)
            return ts.cast(target_type)
        return joined.cast(pa.timestamp(target_type.unit)).cast(target_type)
    except pa.ArrowInvalid:
        return pa.array(
            [_parse_iso_time(v) if v is not None else None for v in arr.to_pylist()],
            type=target_type,
        )


class SpillableArrowBuffer:
    """Buffers Arrow tables in memory up to threshold_bytes, then spills to an Arrow IPC file."""

    def __init__(self, threshold_bytes: int, prefix: str = "spill") -> None:
        self._threshold = threshold_bytes if threshold_bytes > 0 else DEFAULT_SPILL_THRESHOLD_BYTES
        self._prefix = make_temp_dir_prefix(prefix)
        self._schema: t.Optional[pa.Schema] = None
        self._chunks: t.List[pa.Table] = []
        self._total_rows = 0
        self._total_bytes = 0
        self._tmp_dir: t.Optional[tempfile.TemporaryDirectory] = None
        self._ipc_path: t.Optional[str] = None
        self._ipc_writer: t.Any = None
        self._finalized: bool = False
        self._closed: bool = False
        self._active_iters: t.Set[t.Iterator[t.Any]] = set()

    @property
    def total_rows(self) -> int:
        return self._total_rows

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def spilled(self) -> bool:
        return self._ipc_path is not None

    @property
    def schema(self) -> t.Optional[pa.Schema]:
        return self._schema

    def _spill_to_disk(self) -> None:
        assert self._schema is not None
        self._tmp_dir = tempfile.TemporaryDirectory(prefix=self._prefix)
        self._ipc_path = os.path.join(self._tmp_dir.name, "staged.arrow")
        self._ipc_writer = pa.ipc.new_file(self._ipc_path, self._schema)
        for chunk in self._chunks:
            for batch in chunk.to_batches():
                if batch.num_rows > 0:
                    self._ipc_writer.write_batch(batch)
        self._chunks.clear()

    def append(self, chunk: pa.Table) -> None:
        if self._closed:
            raise RuntimeError("Cannot append to a closed SpillableArrowBuffer.")
        if self._finalized:
            raise RuntimeError("Cannot append to a finalized SpillableArrowBuffer.")
        if chunk.num_rows == 0:
            return
        if self._schema is None:
            self._schema = chunk.schema
        elif chunk.schema != self._schema:
            chunk = chunk.cast(self._schema)
        self._total_rows += chunk.num_rows
        self._total_bytes += chunk.nbytes
        if self._ipc_writer is not None:
            for batch in chunk.to_batches():
                if batch.num_rows > 0:
                    self._ipc_writer.write_batch(batch)
            return
        self._chunks.append(chunk)
        if self._total_bytes > self._threshold:
            self._spill_to_disk()

    def finalize(self) -> None:
        self._finalized = True
        if self._ipc_writer is not None:
            self._ipc_writer.close()
            self._ipc_writer = None

    def to_table(self) -> t.Optional[pa.Table]:
        if self._closed:
            raise RuntimeError("Cannot read from a closed SpillableArrowBuffer.")
        self.finalize()
        if self._total_rows == 0:
            return None
        if not self.spilled:
            return self._chunks[0] if len(self._chunks) == 1 else pa.concat_tables(self._chunks)
        assert self._ipc_path is not None
        with pa.ipc.open_file(self._ipc_path) as ipc_reader:
            tbl = ipc_reader.read_all()
        return tbl if tbl.num_rows > 0 else None

    def _iter_raw_batches(self) -> t.Iterator[pa.RecordBatch]:
        if self._closed:
            raise RuntimeError("Cannot read from a closed SpillableArrowBuffer.")
        self.finalize()
        if self._total_rows == 0 or self._schema is None:
            return
        if not self.spilled:
            for chunk in self._chunks:
                for batch in chunk.to_batches():
                    if batch.num_rows > 0:
                        yield batch
            return
        assert self._ipc_path is not None
        with pa.ipc.open_file(self._ipc_path) as ipc_reader:
            for idx in range(ipc_reader.num_record_batches):
                batch = ipc_reader.get_batch(idx)
                if batch.num_rows > 0:
                    yield batch

    def iter_tables(self, max_chunk_bytes: t.Optional[int] = None) -> t.Iterator[pa.Table]:
        if self._closed:
            raise RuntimeError("Cannot read from a closed SpillableArrowBuffer.")
        self.finalize()
        if self._total_rows == 0 or self._schema is None:
            return iter(())
        schema = self._schema
        chunks_snapshot = list(self._chunks)

        def _gen() -> t.Iterator[pa.Table]:
            try:
                if max_chunk_bytes is None:
                    if not self.spilled:
                        for chunk in chunks_snapshot:
                            if chunk.num_rows > 0:
                                yield chunk
                        return
                    assert self._ipc_path is not None
                    with pa.ipc.open_file(self._ipc_path) as ipc_reader:
                        for idx in range(ipc_reader.num_record_batches):
                            batch = ipc_reader.get_batch(idx)
                            if batch.num_rows > 0:
                                yield pa.Table.from_batches([batch], schema=schema)
                    return

                pending: t.List[pa.Table] = []
                pending_bytes = 0
                raw_gen = self._iter_raw_batches()
                self._active_iters.add(raw_gen)
                try:
                    for batch in raw_gen:
                        tbl = pa.Table.from_batches([batch], schema=schema)
                        pending.append(tbl)
                        pending_bytes += tbl.nbytes
                        if pending_bytes >= max_chunk_bytes:
                            yield pending[0] if len(pending) == 1 else pa.concat_tables(pending)
                            pending.clear()
                            pending_bytes = 0
                    if pending:
                        yield pending[0] if len(pending) == 1 else pa.concat_tables(pending)
                finally:
                    self._active_iters.discard(raw_gen)
                    raw_gen.close()
            finally:
                self._active_iters.discard(gen)

        gen = _gen()
        self._active_iters.add(gen)
        return gen

    def to_record_batch_reader(self, empty_schema: t.Optional[pa.Schema] = None) -> pa.RecordBatchReader:
        if self._closed:
            raise RuntimeError("Cannot read from a closed SpillableArrowBuffer.")
        self.finalize()
        target_schema = self._schema or empty_schema
        if target_schema is None:
            raise ValueError("Cannot build RecordBatchReader from an empty SpillableArrowBuffer without schema.")
        if self._total_rows == 0:
            return pa.RecordBatchReader.from_batches(target_schema, ())

        gen = self._iter_raw_batches()
        self._active_iters.add(gen)

        def _tracked() -> t.Iterator[pa.RecordBatch]:
            try:
                yield from gen
            finally:
                self._active_iters.discard(gen)
                self._active_iters.discard(outer)
                gen.close()

        outer = _tracked()
        self._active_iters.add(outer)
        return pa.RecordBatchReader.from_batches(target_schema, outer)

    def close(self) -> None:
        self._finalized = True
        self._closed = True
        for it in list(self._active_iters):
            try:
                close_fn = getattr(it, "close", None)
                if close_fn is not None:
                    close_fn()
            except Exception:
                pass
        self._active_iters.clear()
        if self._ipc_writer is not None:
            try:
                self._ipc_writer.close()
            except Exception:
                pass
            self._ipc_writer = None
        self._chunks.clear()
        self._ipc_path = None
        self._total_rows = 0
        self._total_bytes = 0
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> SpillableArrowBuffer:
        return self

    def __exit__(self, exc_type: t.Any, exc_val: t.Any, exc_tb: t.Any) -> None:
        self.close()


def repeat_arrow_scalar(val: t.Any, num_rows: int, target_type: pa.DataType) -> pa.Array:
    """Builds a constant Arrow array in C++ by casting once and repeating the typed scalar."""
    if val is None:
        return _nulls_for_type(num_rows, target_type)
    if _is_uuid_type(target_type):
        if isinstance(val, UUID):
            raw_bytes = val.bytes
        elif isinstance(val, str):
            raw_bytes = UUID(val.strip()).bytes
        elif isinstance(val, (bytes, bytearray)):
            raw_bytes = bytes(val)
            if len(raw_bytes) != 16:
                raise ValueError(f"UUID bytes must have length 16, got {len(raw_bytes)}.")
        else:
            raise ValueError(f"Cannot convert {type(val).__name__} to Arrow UUID scalar.")
        typed_scalar = pa.ExtensionArray.from_storage(
            target_type,
            pa.array([raw_bytes], type=pa.binary(16)),
        )[0]
        return pa.repeat(typed_scalar, num_rows)
    if pa.types.is_map(target_type):
        items = list(val.items()) if isinstance(val, dict) else list(val)
        try:
            typed_scalar = pa.array([items], type=target_type)[0]
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, ValueError):
            if items:
                keys_arr = _strip_validity_bitmap(cast_array_to_type(pa.array([k for k, _ in items]), target_type.key_type))
                if keys_arr.null_count > 0:
                    raise pa.ArrowInvalid("Map scalar keys cannot contain nulls.")
                vals_arr = cast_array_to_type(pa.array([v for _, v in items]), target_type.item_type)
            else:
                keys_arr = _strip_validity_bitmap(_empty_arrow_array(target_type.key_type))
                vals_arr = _empty_arrow_array(target_type.item_type)
            entries = pa.StructArray.from_arrays(
                [keys_arr, vals_arr],
                fields=[target_type.key_field, target_type.item_field],
            )
            tmp_list = pa.ListArray.from_arrays(pa.array([0, len(items)], type=pa.int32()), entries)
            typed_scalar = pa.Array.from_buffers(
                target_type,
                1,
                tmp_list.buffers()[:2],
                null_count=0,
                offset=0,
                children=[entries],
            )[0]
        return pa.repeat(typed_scalar, num_rows)
    if isinstance(val, UUID):
        val = val.bytes if _is_binary_like(target_type) else str(val)
    elif isinstance(val, str) and pa.types.is_time(target_type):
        val = _parse_iso_time(val)
    typed_scalar = cast_array_to_type(pa.array([val]), target_type)[0]
    return pa.repeat(typed_scalar, num_rows)


def align_arrow_table_to_schema(
    pa_df: pa.Table,
    iceberg_tbl: t.Optional[PyIcebergTable] = None,
    is_positional_insert: bool = False,
    arrow_schema: t.Optional[pa.Schema] = None,
    iceberg_schema: t.Optional[Schema] = None,
) -> pa.Table:
    """Aligns a PyArrow Table to match the target Iceberg table's schema in a single pass."""
    if iceberg_schema is None:
        if iceberg_tbl is None:
            raise ValueError("Either iceberg_tbl or iceberg_schema must be provided.")
        iceberg_schema = iceberg_tbl.schema()
    arrow_schema = arrow_schema or iceberg_schema.as_arrow()

    if is_positional_insert:
        cast_arrays = [
            cast_array_to_type(pa_df.column(i), field.type)
            for i, field in enumerate(arrow_schema)
        ]
        return pa.Table.from_arrays(cast_arrays, schema=arrow_schema)

    col_names = pa_df.column_names
    col_to_idx = {name: i for i, name in enumerate(col_names)}
    df_columns_set = SQLIdentifierSet(col_names)
    cast_arrays = []
    # Reorder columns by name to match the target schema and strictly cast types
    for i, field in enumerate(arrow_schema):
        matched = df_columns_set.get(field.name)
        if matched is not None:
            cast_arrays.append(cast_array_to_type(pa_df.column(col_to_idx[matched]), field.type))
        else:
            # If an optional column is missing from the dataframe, append its default (or nulls)
            iceberg_field = iceberg_schema.fields[i]
            default_val = (
                iceberg_field.write_default
                if iceberg_field.write_default is not None
                else iceberg_field.initial_default
            )
            cast_arrays.append(repeat_arrow_scalar(default_val, pa_df.num_rows, field.type))
    return pa.Table.from_arrays(cast_arrays, schema=arrow_schema)


def build_aligned_record_batch_reader(
    reader: pa.RecordBatchReader,
    prep_batch: t.Callable[[pa.RecordBatch], pa.Table],
) -> t.Tuple[t.Optional[pa.Table], t.Optional[pa.RecordBatchReader]]:
    """Streams non-empty batches through `prep_batch` lazily without buffering the whole reader."""
    first_aligned: t.Optional[pa.Table] = None
    for batch in reader:
        if batch.num_rows == 0:
            continue
        aligned = prep_batch(batch)
        if aligned.num_rows > 0:
            first_aligned = aligned
            break
    if first_aligned is None:
        return None, None

    def _stream() -> t.Iterator[pa.RecordBatch]:
        yield from first_aligned.to_batches()
        for b in reader:
            if b.num_rows > 0:
                yield from prep_batch(b).to_batches()

    return first_aligned, pa.RecordBatchReader.from_batches(first_aligned.schema, _stream())


def validate_static_partition_values(
    aligned: pa.Table,
    expected_parts: t.Dict[str, t.Any],
    arrow_schema: pa.Schema,
) -> None:
    if not expected_parts or aligned.num_rows == 0:
        return
    schema_cols = SQLIdentifierSet(arrow_schema.names)
    aligned_cols = SQLIdentifierSet(aligned.column_names)
    for p_col, p_val in expected_parts.items():
        aligned_col = aligned_cols.get(p_col) or p_col
        schema_col = schema_cols.get(p_col) or aligned_col
        col_arr = aligned[aligned_col]
        if p_val is None:
            if col_arr.null_count != aligned.num_rows:
                raise ValueError(
                    f"Fail Fast: Input rows contain non-NULL values for static partition {p_col}=NULL."
                )
            continue
        if col_arr.null_count > 0:
            raise ValueError(
                f"Fail Fast: Input rows contain NULL values that do not match static partition {p_col}={p_val!r}."
            )
        expected_arr = repeat_arrow_scalar(p_val, 1, arrow_schema.field(schema_col).type)
        if isinstance(col_arr.type, pa.BaseExtensionType):
            flat_arr = col_arr.combine_chunks() if isinstance(col_arr, pa.ChunkedArray) else col_arr
            cmp_arr = flat_arr.storage
            cmp_scalar = expected_arr.storage[0]
        else:
            cmp_arr = col_arr
            cmp_scalar = expected_arr[0]
        cmp_val = cmp_scalar.as_py()
        if pa.types.is_floating(cmp_arr.type) and isinstance(cmp_val, float) and math.isnan(cmp_val):
            mismatch = bool(pc.any(pc.invert(pc.is_nan(cmp_arr))).as_py())
        else:
            mismatch = bool(pc.any(pc.not_equal(cmp_arr, cmp_scalar)).as_py())
        if mismatch:
            raise ValueError(
                f"Fail Fast: Input rows contain values for partition column '{p_col}' that do not match "
                f"static partition specification {p_col}={p_val!r}."
            )


_NAN_SENTINEL = object()


def _freeze_key_val(val: t.Any) -> t.Any:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return _NAN_SENTINEL
    if isinstance(val, dict):
        return tuple((k, _freeze_key_val(v)) for k, v in val.items())
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_key_val(v) for v in val)
    return val


def deduplicate_keys(df: pa.Table, join_cols: t.List[str]) -> pa.Table:
    key_tbl = df.select(join_cols)
    if len(key_tbl) <= 1:
        return key_tbl
    if any(pa.types.is_nested(field.type) for field in key_tbl.schema):
        seen: t.Set[t.Tuple[t.Any, ...]] = set()
        keep_indices: t.List[int] = []
        freeze_flags = [
            pa.types.is_nested(f.type) or pa.types.is_floating(f.type)
            for f in key_tbl.schema
        ]
        col_lists = [col.to_pylist() for col in key_tbl.columns]
        if len(join_cols) == 1:
            freeze0 = freeze_flags[0]
            for idx, val in enumerate(col_lists[0]):
                key = _freeze_key_val(val) if freeze0 else val
                if key not in seen:
                    seen.add(key)
                    keep_indices.append(idx)
        elif any(freeze_flags):
            for idx, row in enumerate(zip(*col_lists)):
                frozen = tuple(_freeze_key_val(v) if fr else v for v, fr in zip(row, freeze_flags))
                if frozen not in seen:
                    seen.add(frozen)
                    keep_indices.append(idx)
        else:
            for idx, row in enumerate(zip(*col_lists)):
                if row not in seen:
                    seen.add(row)
                    keep_indices.append(idx)
        return key_tbl.take(keep_indices)
    uuid_cols: t.List[t.Tuple[str, bool]] = []
    for idx, col_name in enumerate(join_cols):
        field = key_tbl.schema.field(idx)
        if getattr(field.type, "extension_name", None) == "arrow.uuid":
            uuid_cols.append((col_name, field.nullable))
            col = key_tbl.column(idx)
            storage_col = (
                pa.chunked_array([c.storage for c in col.chunks], type=pa.binary(16))
                if isinstance(col, pa.ChunkedArray)
                else col.storage
            )
            key_tbl = key_tbl.set_column(idx, pa.field(col_name, pa.binary(16), nullable=field.nullable), storage_col)
    unique_keys = key_tbl.group_by(join_cols).aggregate([])
    for col_name, orig_nullable in uuid_cols:
        idx = unique_keys.schema.get_field_index(col_name)
        col = unique_keys.column(idx)
        ext_col = pa.chunked_array(
            [pa.ExtensionArray.from_storage(pa.uuid(), c) for c in col.chunks],
            type=pa.uuid(),
        )
        unique_keys = unique_keys.set_column(
            idx, pa.field(col_name, pa.uuid(), nullable=orig_nullable or col.null_count > 0), ext_col
        )
    return unique_keys


def unwrap_uuid_partition_cols(
    df: pa.Table,
    iceberg_tbl: PyIcebergTable,
    *,
    schema: t.Any = None,
    spec: t.Any = None,
) -> pa.Table:
    """Unwraps Arrow UUID extension columns referenced by partition fields to binary(16) storage."""
    eff_spec = spec if spec is not None else iceberg_tbl.spec()
    if eff_spec.is_unpartitioned():
        return df
    eff_schema = schema if schema is not None else iceberg_tbl.schema()
    uuid_part_cols: t.Set[str] = set()
    for pf in eff_spec.fields:
        col_name = eff_schema.find_column_name(pf.source_id)
        if not col_name or "." in col_name:
            continue
        fld = eff_schema.find_field(pf.source_id)
        if isinstance(fld.field_type, UUIDType):
            uuid_part_cols.add(col_name.lower())
    if not uuid_part_cols:
        return df
    out = df
    for idx, field in enumerate(out.schema):
        if field.name.lower() in uuid_part_cols and (
            isinstance(field.type, pa.ExtensionType) or hasattr(field.type, "storage_type")
        ):
            col = out.column(idx)
            storage_type = field.type.storage_type
            unwrapped_col = pa.chunked_array([c.storage for c in col.chunks], type=storage_type)
            out = out.set_column(idx, field.with_type(storage_type), unwrapped_col)
    return out
