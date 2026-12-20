from __future__ import annotations
import typing as t
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.orc as orc

if t.TYPE_CHECKING:
    from fsspec import AbstractFileSystem
    from engines.fs.request_parser import FileOptions

from engines.fs.handlers.base import BaseFileHandler


class ORCFileHandler(BaseFileHandler):
    SUPPORTED_COMPRESSION_CODECS = {"uncompressed", "snappy", "zlib", "lz4", "zstd"}

    @classmethod
    def _needs_sanitization(cls, ftype: pa.DataType) -> bool:
        if (
            pa.types.is_dictionary(ftype)
            or pa.types.is_null(ftype)
            or pa.types.is_uint8(ftype)
            or pa.types.is_uint16(ftype)
            or pa.types.is_uint32(ftype)
            or pa.types.is_uint64(ftype)
            or pa.types.is_float16(ftype)
            or (hasattr(pa.types, "is_decimal32") and pa.types.is_decimal32(ftype))
            or (hasattr(pa.types, "is_decimal64") and pa.types.is_decimal64(ftype))
            or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(ftype))
            or (hasattr(pa.types, "is_binary_view") and pa.types.is_binary_view(ftype))
            or (hasattr(pa.types, "is_list_view") and pa.types.is_list_view(ftype))
            or (hasattr(pa.types, "is_large_list_view") and pa.types.is_large_list_view(ftype))
        ):
            return True
        if pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
            return cls._needs_sanitization(ftype.value_type)
        if pa.types.is_struct(ftype):
            return any(cls._needs_sanitization(ftype.field(i).type) for i in range(ftype.num_fields))
        if pa.types.is_map(ftype):
            return cls._needs_sanitization(ftype.key_type) or cls._needs_sanitization(ftype.item_type)
        return False

    @classmethod
    def _sanitize_type(cls, ftype: pa.DataType, ref_type: t.Optional[pa.DataType] = None) -> pa.DataType:
        if pa.types.is_dictionary(ftype):
            ref_val = ref_type.value_type if (ref_type is not None and pa.types.is_dictionary(ref_type)) else ref_type
            return cls._sanitize_type(ftype.value_type, ref_val)
        if pa.types.is_null(ftype):
            if ref_type is not None and not pa.types.is_null(ref_type):
                return ref_type
            return pa.string()
        if pa.types.is_uint8(ftype):
            return pa.int16()
        if pa.types.is_uint16(ftype):
            return pa.int32()
        if pa.types.is_uint32(ftype):
            return pa.int64()
        if pa.types.is_uint64(ftype):
            if (
                ref_type is not None
                and pa.types.is_decimal128(ref_type)
                and ref_type.precision >= 20
                and ref_type.scale == 0
            ):
                return ref_type
            return pa.int64()
        if pa.types.is_float16(ftype):
            return pa.float32()
        if (hasattr(pa.types, "is_decimal32") and pa.types.is_decimal32(ftype)) or (
            hasattr(pa.types, "is_decimal64") and pa.types.is_decimal64(ftype)
        ):
            return pa.decimal128(ftype.precision, ftype.scale)
        if hasattr(pa.types, "is_string_view") and pa.types.is_string_view(ftype):
            return pa.string()
        if hasattr(pa.types, "is_binary_view") and pa.types.is_binary_view(ftype):
            return pa.binary()
        if hasattr(pa.types, "is_list_view") and pa.types.is_list_view(ftype):
            ref_val = (
                ref_type.value_type
                if (
                    ref_type is not None
                    and (pa.types.is_list(ref_type) or (hasattr(pa.types, "is_list_view") and pa.types.is_list_view(ref_type)))
                )
                else None
            )
            return pa.list_(cls._sanitize_type(ftype.value_type, ref_val))
        if hasattr(pa.types, "is_large_list_view") and pa.types.is_large_list_view(ftype):
            ref_val = (
                ref_type.value_type
                if (
                    ref_type is not None
                    and (
                        pa.types.is_large_list(ref_type)
                        or (hasattr(pa.types, "is_large_list_view") and pa.types.is_large_list_view(ref_type))
                    )
                )
                else None
            )
            return pa.large_list(cls._sanitize_type(ftype.value_type, ref_val))
        if pa.types.is_list(ftype):
            ref_val = ref_type.value_type if (ref_type is not None and pa.types.is_list(ref_type)) else None
            return pa.list_(cls._sanitize_type(ftype.value_type, ref_val))
        if pa.types.is_large_list(ftype):
            ref_val = ref_type.value_type if (ref_type is not None and pa.types.is_large_list(ref_type)) else None
            return pa.large_list(cls._sanitize_type(ftype.value_type, ref_val))
        if pa.types.is_fixed_size_list(ftype):
            ref_val = ref_type.value_type if (ref_type is not None and pa.types.is_fixed_size_list(ref_type)) else None
            return pa.list_(cls._sanitize_type(ftype.value_type, ref_val), ftype.list_size)
        if pa.types.is_struct(ftype):
            fields = []
            for idx in range(ftype.num_fields):
                fld = ftype.field(idx)
                ref_child = None
                if ref_type is not None and pa.types.is_struct(ref_type):
                    r_idx = ref_type.get_field_index(fld.name)
                    if r_idx >= 0:
                        ref_child = ref_type.field(r_idx).type
                fields.append(pa.field(fld.name, cls._sanitize_type(fld.type, ref_child), fld.nullable))
            return pa.struct(fields)
        if pa.types.is_map(ftype):
            ref_key = ref_type.key_type if (ref_type is not None and pa.types.is_map(ref_type)) else None
            ref_item = ref_type.item_type if (ref_type is not None and pa.types.is_map(ref_type)) else None
            return pa.map_(
                cls._sanitize_type(ftype.key_type, ref_key),
                cls._sanitize_type(ftype.item_type, ref_item),
                keys_sorted=ftype.keys_sorted,
            )
        return ftype

    @classmethod
    def _list_view_to_list(cls, c: pa.Array, san_vals: pa.Array, is_large: bool) -> pa.Array:
        n = len(c)
        mask = c.is_null() if c.null_count > 0 else None
        off_np = c.offsets.to_numpy(zero_copy_only=False)
        sz_np = c.sizes.to_numpy(zero_copy_only=False)
        if mask is not None:
            null_np = mask.to_numpy(zero_copy_only=False)
            sz_np = np.where(null_np, 0, sz_np)
        new_off_dtype = np.int64 if is_large else np.int32
        new_offsets = np.empty(n + 1, dtype=new_off_dtype)
        new_offsets[0] = 0
        np.cumsum(sz_np, out=new_offsets[1:])
        total = int(new_offsets[-1])
        if total == 0:
            taken = san_vals.slice(0, 0)
        else:
            idx = np.concatenate([np.arange(o, o + s, dtype=np.int64) for o, s in zip(off_np, sz_np) if s > 0])
            taken = pc.take(san_vals, pa.array(idx, type=pa.int64()))
        list_cls = pa.LargeListArray if is_large else pa.ListArray
        return list_cls.from_arrays(pa.array(new_offsets), taken, mask=mask)

    @classmethod
    def _unify_sanitized_chunks(cls, chunks: t.List[pa.Array]) -> pa.ChunkedArray:
        if len(chunks) > 1:
            first_type = chunks[0].type
            if any(c.type != first_type for c in chunks[1:]):
                unified_type = pa.unify_schemas(
                    [pa.schema([pa.field("x", c.type)]) for c in chunks],
                    promote_options="permissive",
                ).field(0).type
                chunks = [c.cast(unified_type) if c.type != unified_type else c for c in chunks]
        return pa.chunked_array(chunks)

    @classmethod
    def _sanitize_array(
        cls,
        arr: t.Union[pa.Array, pa.ChunkedArray],
        ref_type: t.Optional[pa.DataType] = None,
    ) -> t.Union[pa.Array, pa.ChunkedArray]:
        ftype = arr.type
        if not cls._needs_sanitization(ftype):
            return arr
        is_chunked = isinstance(arr, pa.ChunkedArray)

        if pa.types.is_dictionary(ftype):
            ref_val = ref_type.value_type if (ref_type is not None and pa.types.is_dictionary(ref_type)) else ref_type
            if is_chunked:
                decoded = pa.chunked_array([chunk.dictionary_decode() for chunk in arr.chunks], type=ftype.value_type)
            else:
                decoded = arr.dictionary_decode()
            return cls._sanitize_array(decoded, ref_val)

        if pa.types.is_null(ftype):
            target_type = ref_type if (ref_type is not None and not pa.types.is_null(ref_type)) else pa.string()
            return pa.nulls(len(arr), type=target_type)
        if pa.types.is_uint8(ftype):
            return arr.cast(pa.int16())
        if pa.types.is_uint16(ftype):
            return arr.cast(pa.int32())
        if pa.types.is_uint32(ftype):
            return arr.cast(pa.int64())
        if pa.types.is_uint64(ftype):
            if (
                ref_type is not None
                and pa.types.is_decimal128(ref_type)
                and ref_type.precision >= 20
                and ref_type.scale == 0
            ):
                return arr.cast(ref_type)
            max_val = pc.max(arr).as_py() if len(arr) > 0 else None
            target_type = pa.decimal128(20, 0) if (max_val is not None and max_val > (2**63 - 1)) else pa.int64()
            return arr.cast(target_type)
        if pa.types.is_float16(ftype):
            return arr.cast(pa.float32())
        if (hasattr(pa.types, "is_decimal32") and pa.types.is_decimal32(ftype)) or (
            hasattr(pa.types, "is_decimal64") and pa.types.is_decimal64(ftype)
        ):
            return arr.cast(pa.decimal128(ftype.precision, ftype.scale))
        if hasattr(pa.types, "is_string_view") and pa.types.is_string_view(ftype):
            return arr.cast(pa.string())
        if hasattr(pa.types, "is_binary_view") and pa.types.is_binary_view(ftype):
            return arr.cast(pa.binary())

        if (hasattr(pa.types, "is_list_view") and pa.types.is_list_view(ftype)) or (
            hasattr(pa.types, "is_large_list_view") and pa.types.is_large_list_view(ftype)
        ):
            is_large_lv = hasattr(pa.types, "is_large_list_view") and pa.types.is_large_list_view(ftype)
            ref_val_type = (
                ref_type.value_type
                if (
                    ref_type is not None
                    and (
                        pa.types.is_list(ref_type)
                        or pa.types.is_large_list(ref_type)
                        or (hasattr(pa.types, "is_list_view") and pa.types.is_list_view(ref_type))
                        or (hasattr(pa.types, "is_large_list_view") and pa.types.is_large_list_view(ref_type))
                    )
                )
                else None
            )
            chunks = arr.chunks if is_chunked else [arr]
            if not chunks:
                target_type = cls._sanitize_type(ftype, ref_type)
                return pa.chunked_array([], type=target_type)
            new_chunks = []
            for c in chunks:
                san_vals = cls._sanitize_array(c.values, ref_val_type)
                new_chunks.append(cls._list_view_to_list(c, san_vals, is_large=is_large_lv))
            return cls._unify_sanitized_chunks(new_chunks) if is_chunked else new_chunks[0]

        if pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
            ref_val_type = (
                ref_type.value_type
                if (ref_type is not None and (pa.types.is_list(ref_type) or pa.types.is_large_list(ref_type) or pa.types.is_fixed_size_list(ref_type)))
                else None
            )
            chunks = arr.chunks if is_chunked else [arr]
            if not chunks:
                target_type = cls._sanitize_type(ftype, ref_type)
                return pa.chunked_array([], type=target_type) if target_type != ftype else arr
            new_chunks = []
            changed = False
            for c in chunks:
                if pa.types.is_fixed_size_list(ftype):
                    if ftype.list_size == 0:
                        target_val_type = cls._sanitize_type(ftype.value_type, ref_val_type)
                        if target_val_type != ftype.value_type:
                            changed = True
                            nc = c.cast(pa.list_(target_val_type, 0))
                        else:
                            nc = c
                    else:
                        expected_len = len(c) * ftype.list_size
                        if c.offset > 0 or len(c.values) != expected_len:
                            vals = c.values.slice(c.offset * ftype.list_size, expected_len)
                        else:
                            vals = c.values
                        san_vals = cls._sanitize_array(vals, ref_val_type)
                        if san_vals.type != vals.type:
                            changed = True
                            mask = c.is_null() if c.null_count > 0 else None
                            nc = pa.FixedSizeListArray.from_arrays(san_vals, ftype.list_size, mask=mask)
                        else:
                            nc = c
                else:
                    if c.offset > 0 or (len(c) > 0 and c.offsets[0].as_py() != 0):
                        start = c.offsets[0].as_py() if len(c) > 0 else 0
                        end = c.offsets[-1].as_py() if len(c) > 0 else 0
                        offsets = pc.subtract(c.offsets, pa.scalar(start, type=c.offsets.type))
                        vals = c.values.slice(start, end - start)
                    else:
                        offsets = c.offsets
                        vals = c.values
                    san_vals = cls._sanitize_array(vals, ref_val_type)
                    if san_vals.type != vals.type:
                        changed = True
                        mask = c.is_null() if c.null_count > 0 else None
                        if pa.types.is_large_list(ftype):
                            nc = pa.LargeListArray.from_arrays(offsets, san_vals, mask=mask)
                        else:
                            nc = pa.ListArray.from_arrays(offsets, san_vals, mask=mask)
                    else:
                        nc = c
                new_chunks.append(nc)
            if not changed:
                return arr
            return cls._unify_sanitized_chunks(new_chunks) if is_chunked else new_chunks[0]

        if pa.types.is_struct(ftype):
            chunks = arr.chunks if is_chunked else [arr]
            if not chunks:
                target_type = cls._sanitize_type(ftype, ref_type)
                return pa.chunked_array([], type=target_type) if target_type != ftype else arr
            new_chunks = []
            changed = False
            for c in chunks:
                new_children = []
                new_fields = []
                chunk_changed = False
                for idx in range(ftype.num_fields):
                    fld = ftype.field(idx)
                    ref_child = None
                    if ref_type is not None and pa.types.is_struct(ref_type):
                        r_idx = ref_type.get_field_index(fld.name)
                        if r_idx >= 0:
                            ref_child = ref_type.field(r_idx).type
                    child = c.field(idx)
                    san_child = cls._sanitize_array(child, ref_child)
                    if san_child.type != child.type:
                        changed = True
                        chunk_changed = True
                    new_children.append(san_child)
                    new_fields.append(pa.field(fld.name, san_child.type, fld.nullable))
                if chunk_changed:
                    mask = c.is_null() if c.null_count > 0 else None
                    new_chunks.append(pa.StructArray.from_arrays(new_children, fields=new_fields, mask=mask))
                else:
                    new_chunks.append(c)
            if not changed:
                return arr
            return cls._unify_sanitized_chunks(new_chunks) if is_chunked else new_chunks[0]

        if pa.types.is_map(ftype):
            ref_key = ref_type.key_type if (ref_type is not None and pa.types.is_map(ref_type)) else None
            ref_item = ref_type.item_type if (ref_type is not None and pa.types.is_map(ref_type)) else None
            chunks = arr.chunks if is_chunked else [arr]
            if not chunks:
                target_type = cls._sanitize_type(ftype, ref_type)
                return pa.chunked_array([], type=target_type) if target_type != ftype else arr
            new_chunks = []
            changed = False
            for c in chunks:
                if c.offset > 0 or (len(c) > 0 and c.offsets[0].as_py() != 0):
                    start = c.offsets[0].as_py() if len(c) > 0 else 0
                    end = c.offsets[-1].as_py() if len(c) > 0 else 0
                    offsets = pc.subtract(c.offsets, pa.scalar(start, type=c.offsets.type))
                    keys = c.keys.slice(start, end - start)
                    items = c.items.slice(start, end - start)
                else:
                    offsets = c.offsets
                    keys = c.keys
                    items = c.items
                san_keys = cls._sanitize_array(keys, ref_key)
                san_items = cls._sanitize_array(items, ref_item)
                if san_keys.type != keys.type or san_items.type != items.type:
                    changed = True
                    mask = c.is_null() if c.null_count > 0 else None
                    nc = pa.MapArray.from_arrays(offsets, san_keys, san_items, mask=mask)
                    if ftype.keys_sorted and not nc.type.keys_sorted:
                        nc = nc.cast(pa.map_(san_keys.type, san_items.type, keys_sorted=True))
                    new_chunks.append(nc)
                else:
                    new_chunks.append(c)
            if not changed:
                return arr
            return cls._unify_sanitized_chunks(new_chunks) if is_chunked else new_chunks[0]

        return arr

    @classmethod
    def _widen_decimal_type_for_ints(
        cls,
        unified_type: pa.DataType,
        source_types: t.Sequence[t.Optional[pa.DataType]],
    ) -> pa.DataType:
        int_digits_map = {
            pa.int8(): 3,
            pa.int16(): 5,
            pa.int32(): 10,
            pa.int64(): 19,
        }
        if pa.types.is_decimal128(unified_type):
            max_int_digits = max(
                (int_digits_map[st] for st in source_types if st in int_digits_map),
                default=0,
            )
            if max_int_digits > 0:
                needed_prec = max(unified_type.precision, max_int_digits + unified_type.scale)
                if needed_prec > unified_type.precision:
                    return pa.decimal128(min(38, needed_prec), unified_type.scale)
            return unified_type
        if pa.types.is_list(unified_type):
            src_vals = [st.value_type for st in source_types if st is not None and (pa.types.is_list(st) or pa.types.is_large_list(st) or pa.types.is_fixed_size_list(st))]
            return pa.list_(cls._widen_decimal_type_for_ints(unified_type.value_type, src_vals))
        if pa.types.is_large_list(unified_type):
            src_vals = [st.value_type for st in source_types if st is not None and (pa.types.is_list(st) or pa.types.is_large_list(st) or pa.types.is_fixed_size_list(st))]
            return pa.large_list(cls._widen_decimal_type_for_ints(unified_type.value_type, src_vals))
        if pa.types.is_fixed_size_list(unified_type):
            src_vals = [st.value_type for st in source_types if st is not None and (pa.types.is_list(st) or pa.types.is_large_list(st) or pa.types.is_fixed_size_list(st))]
            return pa.list_(cls._widen_decimal_type_for_ints(unified_type.value_type, src_vals), unified_type.list_size)
        if pa.types.is_struct(unified_type):
            fields = []
            for idx in range(unified_type.num_fields):
                fld = unified_type.field(idx)
                src_children = []
                for st in source_types:
                    if st is not None and pa.types.is_struct(st):
                        r_idx = st.get_field_index(fld.name)
                        if r_idx >= 0:
                            src_children.append(st.field(r_idx).type)
                fields.append(pa.field(fld.name, cls._widen_decimal_type_for_ints(fld.type, src_children), fld.nullable))
            return pa.struct(fields)
        if pa.types.is_map(unified_type):
            src_keys = [st.key_type for st in source_types if st is not None and pa.types.is_map(st)]
            src_items = [st.item_type for st in source_types if st is not None and pa.types.is_map(st)]
            return pa.map_(
                cls._widen_decimal_type_for_ints(unified_type.key_type, src_keys),
                cls._widen_decimal_type_for_ints(unified_type.item_type, src_items),
                keys_sorted=unified_type.keys_sorted,
            )
        return unified_type

    @classmethod
    def _widen_decimal_schema_for_ints(
        cls,
        unified_schema: pa.Schema,
        source_schemas: t.Sequence[pa.Schema],
    ) -> pa.Schema:
        fields = []
        changed = False
        for fld in unified_schema:
            src_types = []
            for s in source_schemas:
                idx = s.get_field_index(fld.name)
                if idx >= 0:
                    src_types.append(s.field(idx).type)
            widened = cls._widen_decimal_type_for_ints(fld.type, src_types)
            if widened != fld.type:
                changed = True
            fields.append(pa.field(fld.name, widened, fld.nullable, fld.metadata))
        return pa.schema(fields, metadata=unified_schema.metadata) if changed else unified_schema

    @classmethod
    def _sanitize_null_columns(cls, table: pa.Table, reference_schema: t.Optional[pa.Schema] = None) -> pa.Table:
        """
        PyArrow's ORC writer does not support Arrow's null, unsigned integer, float16, or
        dictionary (Categorical) types (including nested inside list/struct/map).
        Normalize them to ORC-compatible Arrow types before writing.
        """
        new_columns: t.List[t.Union[pa.Array, pa.ChunkedArray]] = []
        new_fields: t.List[pa.Field] = []
        any_changed = False
        for i, field in enumerate(table.schema):
            ref_type = None
            if reference_schema is not None:
                ref_idx = reference_schema.get_field_index(field.name)
                if ref_idx >= 0:
                    ref_type = reference_schema.field(ref_idx).type
            col = table.column(i)
            sanitized = cls._sanitize_array(col, ref_type=ref_type)
            if sanitized.type != field.type:
                any_changed = True
                new_columns.append(sanitized)
                new_fields.append(pa.field(field.name, sanitized.type, field.nullable))
            else:
                new_columns.append(col)
                new_fields.append(field)
        if not any_changed:
            return table
        return pa.Table.from_arrays(new_columns, schema=pa.schema(new_fields, metadata=table.schema.metadata))

    def read(
        self, 
        fs: AbstractFileSystem, 
        file_path: str, 
        options: t.Optional[FileOptions], 
        metadata_prefix: str
    ) -> t.Iterator[pd.DataFrame]:
        """
        Reads ORC file stripe-by-stripe to keep memory footprint low.
        """
        with fs.open(file_path, "rb") as f:
            orc_file = orc.ORCFile(f)
            num_stripes = orc_file.nstripes
            for i in range(num_stripes):
                stripe_table = orc_file.read_stripe(i)
                df: pd.DataFrame = stripe_table.to_pandas()
                if not df.empty:
                    yield df

    def describe(
        self, 
        fs: AbstractFileSystem, 
        file_path: str, 
        options: t.Optional[FileOptions], 
        metadata_prefix: str
    ) -> t.Optional[pd.DataFrame]:
        """
        Infers schema directly from the ORC footer metadata without decompressing any stripe.
        """
        with fs.open(file_path, "rb") as f:
            orc_file = orc.ORCFile(f)
            return orc_file.schema.empty_table().to_pandas(types_mapper=pd.ArrowDtype)

    def _write_impl(
        self, 
        fs: AbstractFileSystem, 
        df: pd.DataFrame, 
        write_path: str, 
        options: t.Optional[FileOptions], 
        metadata_prefix: str
    ) -> pd.DataFrame:
        clean_df = self._drop_metadata_columns(df, metadata_prefix)

        compression = self._resolve_compression(write_path, options, self.SUPPORTED_COMPRESSION_CODECS)
        compression_arg = compression.upper() if compression else "UNCOMPRESSED"

        table = self._sanitize_null_columns(pa.Table.from_pandas(clean_df, preserve_index=False))
        with fs.open(write_path, "wb") as f:
            orc.write_table(table, f, compression=compression_arg)

        return clean_df

    def _append_impl(
        self, 
        fs: AbstractFileSystem, 
        df: pd.DataFrame, 
        read_path: str, 
        write_path: str, 
        options: t.Optional[FileOptions], 
        metadata_prefix: str
    ) -> pd.DataFrame:
        new_df = self._drop_metadata_columns(df, metadata_prefix)
        new_table = pa.Table.from_pandas(new_df, preserve_index=False)

        explicit_codec = bool(
            options and options.compression_codec and options.compression_codec.strip().lower() != "infer"
        )
        compression = self._resolve_compression(write_path, options, self.SUPPORTED_COMPRESSION_CODECS)
        compression_arg = compression.upper() if compression else "UNCOMPRESSED"

        # Read existing ORC dataset safely (only treat FileNotFoundError as a new file)
        try:
            with fs.open(read_path, "rb") as f:
                orc_file = orc.ORCFile(f)
                if not explicit_codec and compression is None:
                    existing_comp = getattr(orc_file, "compression", None)
                    if isinstance(existing_comp, str) and existing_comp.lower() in self.SUPPORTED_COMPRESSION_CODECS:
                        compression_arg = existing_comp.upper()
                existing_schema = orc_file.schema
                existing_names = existing_schema.names
                new_names = new_table.schema.names
                if existing_names != new_names:
                    raise ValueError(
                        f"Schema mismatch for ORC append in '{read_path}'.\n"
                        f"Expected columns: {existing_names}\n"
                        f"Received columns: {new_names}"
                    )

                new_table = self._sanitize_null_columns(new_table, reference_schema=existing_schema)

                # Fast streaming path: when schemas match, stream existing stripes directly
                # without loading the full existing ORC file into memory.
                if existing_schema.equals(new_table.schema, check_metadata=False):
                    with fs.open(write_path, "wb") as out_f:
                        with orc.ORCWriter(out_f, compression=compression_arg) as writer:
                            for i in range(orc_file.nstripes):
                                writer.write(pa.Table.from_batches([orc_file.read_stripe(i)]))
                            if new_table.num_rows > 0 or orc_file.nstripes == 0:
                                writer.write(new_table)
                    return new_df

                # Promotion path: stream stripes while casting each stripe to the unified schema
                unified_schema = pa.unify_schemas(
                    [existing_schema, new_table.schema], promote_options="permissive"
                )
                unified_schema = self._widen_decimal_schema_for_ints(
                    unified_schema, [existing_schema, new_table.schema]
                )
                with fs.open(write_path, "wb") as out_f:
                    with orc.ORCWriter(out_f, compression=compression_arg) as writer:
                        for i in range(orc_file.nstripes):
                            stripe_tbl = pa.Table.from_batches([orc_file.read_stripe(i)]).cast(unified_schema)
                            writer.write(self._sanitize_null_columns(stripe_tbl))
                        if new_table.num_rows > 0 or orc_file.nstripes == 0:
                            writer.write(self._sanitize_null_columns(new_table.cast(unified_schema)))
                return new_df
        except FileNotFoundError:
            # If target file doesn't exist, append acts as write
            combined_table = new_table

        combined_table = self._sanitize_null_columns(combined_table)
        with fs.open(write_path, "wb") as f:
            orc.write_table(combined_table, f, compression=compression_arg)

        return new_df