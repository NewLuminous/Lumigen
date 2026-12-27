import datetime
import decimal
import unittest
from unittest.mock import MagicMock, patch

try:
    import numpy as np
    import pandas as pd
    import pyarrow as pa  # noqa: F401
    import pyspark.sql  # noqa: F401
    import pyspark.sql.types as pyspark_types
    from sqlglot import exp
    from utils.dataset import (
        DataFrameConverter,
        _infer_object_series_type,
        cast_pandas,
        columns_to_types_from_df,
        columns_to_types_from_dtypes,
        get_pandas_type_mappings,
        get_spark_data_type,
        merge_schema_dfs,
        promote_pandas_dtype,
    )

    DATASET_DEPS_AVAILABLE = True
except (ImportError, AttributeError, OSError):
    DATASET_DEPS_AVAILABLE = False


@unittest.skipUnless(DATASET_DEPS_AVAILABLE, "pandas/pyarrow/pyspark/sqlglot are not available")
class TestDatasetUtils(unittest.TestCase):
    def test_get_spark_schema_from_pandas_excludes_non_range_index(self):
        df = pd.DataFrame({"x": [1, 2]}, index=[10, 20])
        schema = DataFrameConverter._get_spark_schema_from_pandas(df)
        self.assertEqual([f.name for f in schema.fields], ["x"])

    def test_get_spark_schema_from_pandas_mixed_object_preserves_nulls_and_input(self):
        df = pd.DataFrame({"col": [b"abc", 1, None]})
        DataFrameConverter._get_spark_schema_from_pandas(df)
        self.assertIsNone(df["col"].iloc[2])

    def test_to_records_does_not_mutate_input_dataframe(self):
        df = pd.DataFrame({"a": [1.0, np.nan]})
        records = DataFrameConverter.to_records(df)
        self.assertEqual(df["a"].dtype, np.dtype("float64"))
        self.assertTrue(pd.isna(df["a"].iloc[1]))
        self.assertIsNone(records[1]["a"])

    def test_cast_pandas_date_returns_series_and_handles_nulls(self):
        df = pd.DataFrame({"d": ["2025-01-01", None]})
        res = cast_pandas(df, "d", "date")
        self.assertIsInstance(res, pd.Series)
        self.assertTrue(pd.isna(res.iloc[1]))

    def test_cast_pandas_timestamp_with_precision_and_timezone(self):
        df = pd.DataFrame({"ts": ["2025-01-01T12:00:00Z"]})
        res = cast_pandas(df, "ts", "timestamp(6) with time zone")
        self.assertIsInstance(res.dtype, pd.DatetimeTZDtype)

    def test_columns_to_types_from_df_object_column_with_timestamp_and_numpy_scalars(self):
        df = pd.DataFrame(
            {
                "ts": pd.Series([pd.Timestamp("2025-01-01"), None], dtype=object),
                "n": pd.Series([np.int64(42), None], dtype=object),
            }
        )
        types = columns_to_types_from_df(df)
        self.assertEqual(types["ts"], exp.DataType.build(exp.DataType.Type.TIMESTAMP))
        self.assertEqual(types["n"], exp.DataType.build(exp.DataType.Type.BIGINT))

    def test_columns_to_types_preserves_categorical_period_and_interval_as_userdefined(self):
        df = pd.DataFrame(
            {
                "c": pd.Categorical([1, 2, 3]),
                "p": pd.period_range("2020-01", periods=3, freq="M"),
                "iv": pd.interval_range(0, 3),
            }
        )
        expected = exp.DataType.build(exp.DataType.Type.USERDEFINED)
        for label, types in (
            ("from_df", columns_to_types_from_df(df)),
            ("from_dtypes", columns_to_types_from_dtypes(df.dtypes.items())),
        ):
            with self.subTest(label):
                self.assertEqual(types["c"], expected)
                self.assertEqual(types["p"], expected)
                self.assertEqual(types["iv"], expected)

    def test_infer_object_series_type_duplicate_index_strided_fallback_does_not_return_null(self):
        series = pd.Series(
            [None, 42] + [None] * 1999,
            index=[0, 0] + list(range(1, 2000)),
            dtype=object,
        )
        inferred = _infer_object_series_type(series, get_pandas_type_mappings(), sample_size=1000)
        self.assertEqual(inferred, exp.DataType.build(exp.DataType.Type.BIGINT))

    def test_merge_schema_dfs_inspects_beyond_first_non_null_in_object_column(self):
        df1 = pd.DataFrame({"x": pd.Series([1, "hello"], dtype=object)})
        df2 = pd.DataFrame({"x": pd.Series([2], dtype="int64")})
        merged = merge_schema_dfs([df1, df2])
        self.assertFalse(pd.api.types.is_integer_dtype(merged["x"].dtype))

    def test_to_records_converts_non_numeric_missing_values_to_none(self):
        df = pd.DataFrame(
            {
                "s": pd.Series(["a", None], dtype="string"),
                "b": pd.Series([True, None], dtype="boolean"),
                "o": pd.Series(["x", np.nan], dtype=object),
            }
        )
        records = DataFrameConverter.to_records(df)
        self.assertIsNone(records[1]["s"])
        self.assertIsNone(records[1]["b"])
        self.assertIsNone(records[1]["o"])

    def test_cast_pandas_tz_aware_to_naive_timestamp_and_nullable_uint(self):
        with self.subTest("tz_aware_to_naive_timestamp"):
            df = pd.DataFrame({"ts": [pd.Timestamp("2025-01-01 12:00:00", tz="UTC")]})
            res = cast_pandas(df, "ts", "timestamp")
            self.assertEqual(res.dtype, np.dtype("datetime64[ns]"))

        with self.subTest("nullable_uint8"):
            df = pd.DataFrame({"n": [1.0, np.nan]})
            res = cast_pandas(df, "n", "uint8")
            self.assertEqual(res.iloc[0], 1)
            self.assertTrue(pd.isna(res.iloc[1]))

    def test_columns_to_types_from_df_supports_pyspark_udt_subclass(self):
        class DummyUDT(pyspark_types.UserDefinedType):
            pass

        mock_df = MagicMock(spec=pyspark.sql.DataFrame)
        mock_df.schema = pyspark_types.StructType([pyspark_types.StructField("u", DummyUDT())])
        types = columns_to_types_from_df(mock_df)
        self.assertEqual(types["u"], exp.DataType.build(exp.DataType.Type.USERDEFINED))

    def test_promote_pandas_dtype_preserves_higher_temporal_and_binary_precision(self):
        with self.subTest("datetime_unit_widening"):
            self.assertEqual(
                promote_pandas_dtype(np.dtype("datetime64[s]"), np.dtype("datetime64[ns]")),
                np.dtype("datetime64[ns]"),
            )

        with self.subTest("arrow_time64_ns_not_downgraded"):
            self.assertEqual(
                promote_pandas_dtype(pd.ArrowDtype(pa.time64("ns")), pd.ArrowDtype(pa.time64("us"))),
                pd.ArrowDtype(pa.time64("ns")),
            )

        with self.subTest("arrow_large_binary_not_downgraded"):
            self.assertEqual(
                promote_pandas_dtype(pd.ArrowDtype(pa.large_binary()), pd.ArrowDtype(pa.binary())),
                pd.ArrowDtype(pa.large_binary()),
            )

    def test_strided_fallback_inspects_beyond_first_non_null_for_mixed_types(self):
        values = [None, 1, None, "hello"] + [None] * 1997

        with self.subTest("infer_object_series_type"):
            inferred = _infer_object_series_type(
                pd.Series(values, dtype=object),
                get_pandas_type_mappings(),
                sample_size=1000,
            )
            self.assertEqual(inferred, exp.DataType.build(exp.DataType.Type.TEXT))

        with self.subTest("merge_schema_dfs"):
            df1 = pd.DataFrame({"x": pd.Series(values, dtype=object)})
            df2 = pd.DataFrame({"x": pd.Series([2], dtype="int64")})
            merged = merge_schema_dfs([df1, df2])
            self.assertFalse(pd.api.types.is_integer_dtype(merged["x"].dtype))

    def test_columns_to_types_from_df_preserves_tz_aware_datetime_in_object_column(self):
        df = pd.DataFrame(
            {
                "ts": pd.Series(
                    [datetime.datetime(2025, 1, 1, 12, 0, tzinfo=datetime.timezone.utc), None],
                    dtype=object,
                )
            }
        )
        types = columns_to_types_from_df(df)
        self.assertEqual(types["ts"], exp.DataType.build(exp.DataType.Type.TIMESTAMPTZ))

    def test_to_pandas_chunks_rejects_non_positive_chunk_size(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        with self.assertRaises(ValueError):
            list(DataFrameConverter.to_pandas_chunks(df, chunk_size=-1))

    def test_promote_pandas_dtype_object_is_widest_and_associative(self):
        with self.subTest("object_with_int64"):
            self.assertEqual(
                promote_pandas_dtype(np.dtype("object"), np.dtype("int64")),
                np.dtype("object"),
            )
            self.assertEqual(
                promote_pandas_dtype(np.dtype("int64"), np.dtype("object")),
                np.dtype("object"),
            )

        with self.subTest("three_way_merge_preserves_object"):
            step1 = promote_pandas_dtype(np.dtype("int64"), pd.StringDtype())
            step2 = promote_pandas_dtype(step1, np.dtype("int64"))
            self.assertEqual(step2, np.dtype("object"))

    def test_promote_pandas_dtype_preserves_timedelta_and_arrow_duration(self):
        with self.subTest("numpy_timedelta_widening"):
            self.assertEqual(
                promote_pandas_dtype(np.dtype("timedelta64[s]"), np.dtype("timedelta64[ns]")),
                np.dtype("timedelta64[ns]"),
            )

        with self.subTest("arrow_duration_widening"):
            self.assertEqual(
                promote_pandas_dtype(pd.ArrowDtype(pa.duration("s")), pd.ArrowDtype(pa.duration("ns"))),
                pd.ArrowDtype(pa.duration("ns")),
            )

    def test_promote_pandas_dtype_preserves_arrow_string_dtypes(self):
        with self.subTest("arrow_string_and_large_string"):
            self.assertNotEqual(
                promote_pandas_dtype(pd.ArrowDtype(pa.string()), pd.ArrowDtype(pa.large_string())),
                np.dtype("object"),
            )

        with self.subTest("pandas_string_and_arrow_large_string"):
            self.assertNotEqual(
                promote_pandas_dtype(pd.StringDtype(), pd.ArrowDtype(pa.large_string())),
                np.dtype("object"),
            )

    def test_infer_object_series_type_promotes_mixed_date_and_datetime_to_timestamp(self):
        series = pd.Series(
            [datetime.date(2025, 1, 1), datetime.datetime(2025, 1, 1, 12, 0)],
            dtype=object,
        )
        self.assertEqual(
            _infer_object_series_type(series, get_pandas_type_mappings()),
            exp.DataType.build(exp.DataType.Type.TIMESTAMP),
        )

    def test_infer_object_series_type_widens_mixed_integers_without_floating_downgrade(self):
        with self.subTest("signed_ints"):
            series = pd.Series([np.int32(1), np.int64(2)], dtype=object)
            self.assertEqual(
                _infer_object_series_type(series, get_pandas_type_mappings()),
                exp.DataType.build(exp.DataType.Type.BIGINT),
            )

        with self.subTest("unsigned_ints"):
            series = pd.Series([np.uint8(1), np.uint32(2)], dtype=object)
            self.assertIn(
                _infer_object_series_type(series, get_pandas_type_mappings()).this,
                exp.DataType.UNSIGNED_INTEGER_TYPES,
            )

    def test_merge_schema_dfs_handles_numpy_temporal_scalars_in_object_columns(self):
        df1 = pd.DataFrame(
            {
                "ts": pd.Series([np.datetime64("2025-01-01T12:00:00")], dtype=object),
                "td": pd.Series([np.timedelta64(5, "s")], dtype=object),
            }
        )
        df2 = pd.DataFrame(
            {
                "ts": pd.Series([None], dtype=object),
                "td": pd.Series([None], dtype=object),
            }
        )
        merged = merge_schema_dfs([df1, df2])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(merged["ts"].dtype))
        self.assertTrue(pd.api.types.is_timedelta64_dtype(merged["td"].dtype))

    def test_cast_pandas_arrow_tz_aware_timestamp_to_naive_timestamp(self):
        df = pd.DataFrame(
            {
                "ts": pd.Series(
                    [pd.Timestamp("2025-01-01 12:00:00", tz="UTC")],
                    dtype=pd.ArrowDtype(pa.timestamp("us", tz="UTC")),
                )
            }
        )
        res = cast_pandas(df, "ts", "timestamp")
        self.assertEqual(res.dtype, np.dtype("datetime64[ns]"))

    def test_promote_pandas_dtype_widens_coarse_timedelta_units(self):
        with self.subTest("days_and_nanoseconds"):
            self.assertEqual(
                promote_pandas_dtype(np.dtype("timedelta64[D]"), np.dtype("timedelta64[ns]")),
                np.dtype("timedelta64[ns]"),
            )

        with self.subTest("hours_and_seconds"):
            self.assertEqual(
                promote_pandas_dtype(np.dtype("timedelta64[h]"), np.dtype("timedelta64[s]")),
                np.dtype("timedelta64[s]"),
            )

    def test_promote_pandas_dtype_incompatible_arrow_struct_and_map_fall_back_to_object(self):
        with self.subTest("incompatible_structs"):
            dt1 = pd.ArrowDtype(pa.struct([("a", pa.int64())]))
            dt2 = pd.ArrowDtype(pa.struct([("a", pa.string())]))
            self.assertEqual(promote_pandas_dtype(dt1, dt2), np.dtype("object"))
            self.assertEqual(promote_pandas_dtype(dt2, dt1), np.dtype("object"))

        with self.subTest("incompatible_maps"):
            dt1 = pd.ArrowDtype(pa.map_(pa.string(), pa.int64()))
            dt2 = pd.ArrowDtype(pa.map_(pa.string(), pa.string()))
            self.assertEqual(promote_pandas_dtype(dt1, dt2), np.dtype("object"))
            self.assertEqual(promote_pandas_dtype(dt2, dt1), np.dtype("object"))

    def test_cast_pandas_mixed_timezone_strings_to_naive_timestamp(self):
        df = pd.DataFrame({"ts": ["2025-01-01T12:00:00+02:00", "2025-01-01T10:00:00+00:00"]})
        res = cast_pandas(df, "ts", "timestamp")
        self.assertEqual(res.dtype, np.dtype("datetime64[ns]"))
        self.assertEqual(
            list(res),
            [pd.Timestamp("2025-01-01 10:00:00"), pd.Timestamp("2025-01-01 10:00:00")],
        )

    def test_get_spark_data_type_strips_whitespace_around_complex_type_name(self):
        with patch("pyspark.sql.types._parse_datatype_string", side_effect=lambda ddl: ddl) as mock_parse:
            res = get_spark_data_type("  array  ", ["int"])
        mock_parse.assert_called_once_with("array<int>")
        self.assertEqual(res, "array<int>")

    def test_arrow_null_dtype_promotes_to_concrete_dtype(self):
        with self.subTest("promote_with_numpy_int64"):
            self.assertEqual(
                promote_pandas_dtype(pd.ArrowDtype(pa.null()), np.dtype("int64")),
                np.dtype("int64"),
            )
            self.assertEqual(
                promote_pandas_dtype(np.dtype("int64"), pd.ArrowDtype(pa.null())),
                np.dtype("int64"),
            )

        with self.subTest("promote_with_arrow_int64"):
            self.assertEqual(
                promote_pandas_dtype(pd.ArrowDtype(pa.null()), pd.ArrowDtype(pa.int64())),
                pd.ArrowDtype(pa.int64()),
            )

        with self.subTest("merge_schema_dfs_arrow_null_with_int64"):
            df1 = pd.DataFrame({"x": pd.Series([None], dtype=pd.ArrowDtype(pa.null()))})
            df2 = pd.DataFrame({"x": pd.Series([1], dtype="int64")})
            merged = merge_schema_dfs([df1, df2])
            self.assertTrue(pd.api.types.is_integer_dtype(merged["x"].dtype))

    def test_cast_pandas_date_handles_mixed_timezone_strings(self):
        df = pd.DataFrame({"ts": ["2025-01-01T12:00:00+02:00", "2025-01-01T10:00:00+00:00"]})
        res = cast_pandas(df, "ts", "date")
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(res.dtype))
        self.assertEqual(
            list(res.dt.date),
            [datetime.date(2025, 1, 1), datetime.date(2025, 1, 1)],
        )

    def test_coerce_mixed_object_column_to_str_preserves_numpy_nat_as_none(self):
        series = pd.Series([np.datetime64("NaT"), np.timedelta64("NaT"), 1, "a"], dtype=object)
        res = DataFrameConverter._coerce_mixed_object_column_to_str(series)
        self.assertIsNone(res.iloc[0])
        self.assertIsNone(res.iloc[1])
        self.assertEqual(res.iloc[2], "1")
        self.assertEqual(res.iloc[3], "a")

    def test_arrow_type_mapping_and_promotion_handles_dictionary_view_and_interval_types(self):
        with self.subTest("columns_to_types_from_dtypes"):
            dtypes = [
                ("dict_str", pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))),
                ("str_view", pd.ArrowDtype(pa.string_view())),
                ("bin_view", pd.ArrowDtype(pa.binary_view())),
                ("list_view", pd.ArrowDtype(pa.list_view(pa.int64()))),
                ("interval", pd.ArrowDtype(pa.month_day_nano_interval())),
            ]
            types = columns_to_types_from_dtypes(dtypes)
            self.assertEqual(types["dict_str"], exp.DataType.build(exp.DataType.Type.TEXT))
            self.assertEqual(types["str_view"], exp.DataType.build(exp.DataType.Type.TEXT))
            self.assertEqual(types["bin_view"], exp.DataType.build(exp.DataType.Type.BINARY))
            self.assertEqual(types["list_view"], exp.DataType.build(exp.DataType.Type.ARRAY))
            self.assertEqual(types["interval"], exp.DataType.build(exp.DataType.Type.INTERVAL))

        with self.subTest("promote_string_view_and_binary_view"):
            self.assertNotEqual(
                promote_pandas_dtype(pd.ArrowDtype(pa.string_view()), pd.ArrowDtype(pa.string())),
                np.dtype("object"),
            )
            self.assertNotEqual(
                promote_pandas_dtype(pd.ArrowDtype(pa.binary_view()), pd.ArrowDtype(pa.binary())),
                np.dtype("object"),
            )

    def test_promote_pandas_dtype_preserves_nullability_and_is_commutative_with_extension_dtypes(self):
        for np_dt, ext_dt in (
            (np.dtype("bool"), pd.BooleanDtype()),
            (np.dtype("int64"), pd.Int64Dtype()),
            (np.dtype("float64"), pd.Float64Dtype()),
        ):
            with self.subTest(np_dt=np_dt, ext_dt=ext_dt):
                self.assertEqual(promote_pandas_dtype(np_dt, ext_dt), ext_dt)
                self.assertEqual(promote_pandas_dtype(ext_dt, np_dt), ext_dt)

    def test_promote_pandas_dtype_different_timezones_is_commutative_and_normalizes_to_utc(self):
        dt_utc = pd.DatetimeTZDtype("ns", "UTC")
        dt_tokyo = pd.DatetimeTZDtype("ns", "Asia/Tokyo")
        self.assertEqual(promote_pandas_dtype(dt_utc, dt_tokyo), dt_utc)
        self.assertEqual(promote_pandas_dtype(dt_tokyo, dt_utc), dt_utc)

    def test_cast_pandas_bool_from_strings_and_struct_from_pyspark_row(self):
        with self.subTest("bool_strings_without_nulls"):
            df = pd.DataFrame({"b": ["true", "false"]})
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(list(res), [True, False])

        with self.subTest("bool_strings_with_nulls"):
            df = pd.DataFrame({"b": ["true", "false", None]})
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(res.iloc[0], True)
            self.assertEqual(res.iloc[1], False)
            self.assertTrue(pd.isna(res.iloc[2]))

        with self.subTest("struct_from_pyspark_row"):
            df = pd.DataFrame({"s": [pyspark_types.Row(a=1, b=2), None]})
            res = cast_pandas(df, "s", "struct<a: int, b: int>")
            self.assertEqual(res.iloc[0], {"a": 1, "b": 2})
            self.assertIsNone(res.iloc[1])

    def test_merge_schema_dfs_preserves_unsigned_uint64_scalars_without_signed_overflow(self):
        df1 = pd.DataFrame({"u": pd.Series([np.uint64(2**63)], dtype=object)})
        df2 = pd.DataFrame({"u": pd.Series([None], dtype=object)})
        merged = merge_schema_dfs([df1, df2])
        self.assertEqual(merged["u"].dtype, np.dtype("uint64"))

    def test_promote_pandas_dtype_preserves_nullability_across_different_numeric_widths(self):
        for narrow_ext, wide_np, expected in (
            (pd.Int32Dtype(), np.dtype("int64"), pd.Int64Dtype()),
            (pd.UInt8Dtype(), np.dtype("uint32"), pd.UInt32Dtype()),
            (pd.Float32Dtype(), np.dtype("float64"), pd.Float64Dtype()),
        ):
            with self.subTest(narrow_ext=narrow_ext, wide_np=wide_np):
                self.assertEqual(promote_pandas_dtype(narrow_ext, wide_np), expected)
                self.assertEqual(promote_pandas_dtype(wide_np, narrow_ext), expected)

    def test_promote_pandas_dtype_does_not_treat_numpy_bytes_as_string(self):
        with self.subTest("bytes_with_string"):
            self.assertEqual(
                promote_pandas_dtype(np.dtype("S10"), pd.StringDtype()),
                np.dtype("object"),
            )
            self.assertEqual(
                promote_pandas_dtype(pd.StringDtype(), np.dtype("S10")),
                np.dtype("object"),
            )

        with self.subTest("bytes_with_bytes"):
            res = promote_pandas_dtype(np.dtype("S10"), np.dtype("S20"))
            self.assertNotIsInstance(res, pd.StringDtype)

    def test_promote_pandas_dtype_does_not_mispromote_boolean_categorical(self):
        with self.subTest("categorical_bool_with_numpy_bool"):
            res = promote_pandas_dtype(pd.CategoricalDtype([True]), np.dtype("bool"))
            self.assertNotIsInstance(res, pd.CategoricalDtype)

        with self.subTest("disjoint_categorical_bools"):
            dt1 = pd.CategoricalDtype([True])
            dt2 = pd.CategoricalDtype([False])
            self.assertNotEqual(promote_pandas_dtype(dt1, dt2), dt1)
            self.assertEqual(promote_pandas_dtype(dt1, dt2), promote_pandas_dtype(dt2, dt1))

    def test_promote_pandas_dtype_unwraps_arrow_dictionary_dtypes(self):
        with self.subTest("dict_string_with_arrow_string"):
            res = promote_pandas_dtype(
                pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string())),
                pd.ArrowDtype(pa.string()),
            )
            self.assertNotEqual(res, np.dtype("object"))

        with self.subTest("dict_int64_with_numpy_int64"):
            res = promote_pandas_dtype(
                pd.ArrowDtype(pa.dictionary(pa.int32(), pa.int64())),
                np.dtype("int64"),
            )
            self.assertTrue(pd.api.types.is_integer_dtype(res))

    def test_cast_pandas_bool_handles_nullable_non_binary_floats_and_categorical_strings(self):
        with self.subTest("float_with_nan_and_non_01_values"):
            df = pd.DataFrame({"b": [2.0, 0.0, np.nan]})
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(res.iloc[0], True)
            self.assertEqual(res.iloc[1], False)
            self.assertTrue(pd.isna(res.iloc[2]))

        with self.subTest("categorical_bool_strings"):
            df = pd.DataFrame({"b": pd.Categorical(["true", "false"])})
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(list(res), [True, False])

        with self.subTest("categorical_bool_strings_with_null"):
            df = pd.DataFrame({"b": pd.Categorical(["true", "false", None])})
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(res.iloc[0], True)
            self.assertEqual(res.iloc[1], False)
            self.assertTrue(pd.isna(res.iloc[2]))

    def test_get_spark_schema_from_pandas_handles_nested_nulls_and_wider_arrow_or_uint_dtypes(self):
        with self.subTest("nested_null_in_array_and_struct"):
            df = pd.DataFrame({"arr": [[None], []], "s": [{"a": None}, {"a": None}]})
            schema = DataFrameConverter._get_spark_schema_from_pandas(df)
            self.assertNotIsInstance(schema["arr"].dataType.elementType, pyspark_types.NullType)
            self.assertNotIsInstance(schema["s"].dataType["a"].dataType, pyspark_types.NullType)

        for label, series in (
            ("uint8", pd.Series([1, 2], dtype="uint8")),
            ("large_string", pd.Series(["a"], dtype=pd.ArrowDtype(pa.large_string()))),
            ("large_binary", pd.Series([b"a"], dtype=pd.ArrowDtype(pa.large_binary()))),
            ("date64", pd.Series([datetime.date(2025, 1, 1)], dtype=pd.ArrowDtype(pa.date64()))),
        ):
            with self.subTest(label):
                schema = DataFrameConverter._get_spark_schema_from_pandas(pd.DataFrame({"c": series}))
                self.assertEqual([f.name for f in schema.fields], ["c"])

    def test_columns_to_types_from_df_preserves_unsigned_uint64_python_int_in_object_column(self):
        df = pd.DataFrame({"u": pd.Series([2**63, None], dtype=object)})
        types = columns_to_types_from_df(df)
        self.assertEqual(types["u"], exp.DataType.build(exp.DataType.Type.UBIGINT))

    def test_get_spark_schema_from_pandas_handles_nested_structs_and_temporal_collections(self):
        with self.subTest("nested_struct"):
            df = pd.DataFrame({"s": [{"a": {"b": 1}}]})
            schema = DataFrameConverter._get_spark_schema_from_pandas(df)
            self.assertIsInstance(schema["s"].dataType, pyspark_types.StructType)
            self.assertIsInstance(schema["s"].dataType["a"].dataType, pyspark_types.StructType)

        with self.subTest("array_of_timestamps"):
            df = pd.DataFrame({"ts_arr": [[datetime.datetime(2025, 1, 1, 12, 0)]]})
            schema = DataFrameConverter._get_spark_schema_from_pandas(df)
            self.assertIsInstance(schema["ts_arr"].dataType, pyspark_types.ArrayType)
            self.assertIsInstance(schema["ts_arr"].dataType.elementType, pyspark_types.TimestampType)

        with self.subTest("map_with_timestamp_value"):
            df = pd.DataFrame(
                {"m": pd.Series([], dtype=pd.ArrowDtype(pa.map_(pa.string(), pa.timestamp("us"))))}
            )
            schema = DataFrameConverter._get_spark_schema_from_pandas(df)
            self.assertIsInstance(schema["m"].dataType, pyspark_types.MapType)
            self.assertIsInstance(schema["m"].dataType.valueType, pyspark_types.TimestampType)

    def test_promote_pandas_dtype_does_not_downgrade_sparse_numeric_or_datetime_precision(self):
        with self.subTest("sparse_int32_with_int64"):
            res = promote_pandas_dtype(pd.SparseDtype(np.int32), np.dtype("int64"))
            self.assertEqual(getattr(res, "subtype", res).itemsize, 8)

        with self.subTest("sparse_float32_with_float64"):
            res = promote_pandas_dtype(pd.SparseDtype(np.float32), np.dtype("float64"))
            self.assertEqual(getattr(res, "subtype", res).itemsize, 8)

        with self.subTest("sparse_datetime_ns_with_s"):
            res = promote_pandas_dtype(
                pd.SparseDtype(np.dtype("datetime64[ns]")),
                np.dtype("datetime64[s]"),
            )
            self.assertEqual(np.datetime_data(getattr(res, "subtype", res))[0], "ns")

    def test_cast_pandas_bool_parses_arrow_string_view_and_dictionary_string(self):
        for label, pa_dtype in (
            ("string_view", pa.string_view()),
            ("dict_string", pa.dictionary(pa.int32(), pa.string())),
        ):
            with self.subTest(label=label, nullable=False):
                df = pd.DataFrame({"b": pd.Series(["true", "false"], dtype=pd.ArrowDtype(pa_dtype))})
                res = cast_pandas(df, "b", "bool")
                self.assertEqual(list(res), [True, False])

            with self.subTest(label=label, nullable=True):
                df = pd.DataFrame({"b": pd.Series(["true", "false", None], dtype=pd.ArrowDtype(pa_dtype))})
                res = cast_pandas(df, "b", "bool")
                self.assertEqual(res.iloc[0], True)
                self.assertEqual(res.iloc[1], False)
                self.assertTrue(pd.isna(res.iloc[2]))

    def test_merge_schema_dfs_preserves_unsigned_narrow_numpy_integers_in_object_columns(self):
        for np_scalar, target_dtype in (
            (np.uint8(1), "uint8"),
            (np.uint16(1), "uint16"),
            (np.uint32(1), "uint32"),
        ):
            with self.subTest(target_dtype=target_dtype):
                df1 = pd.DataFrame({"u": pd.Series([np_scalar], dtype=object)})
                df2 = pd.DataFrame({"u": pd.Series([2], dtype=target_dtype)})
                merged = merge_schema_dfs([df1, df2])
                self.assertTrue(pd.api.types.is_unsigned_integer_dtype(merged["u"].dtype))

    def test_infer_object_series_type_promotes_mixed_decimal_and_int_to_decimal(self):
        series = pd.Series([decimal.Decimal("1.5"), 2], dtype=object)
        self.assertEqual(
            _infer_object_series_type(series, get_pandas_type_mappings()),
            exp.DataType.build(exp.DataType.Type.DECIMAL),
        )

    def test_promote_pandas_dtype_does_not_downgrade_sparse_timedelta_precision(self):
        res = promote_pandas_dtype(
            pd.SparseDtype(np.dtype("timedelta64[ns]")),
            np.dtype("timedelta64[s]"),
        )
        self.assertEqual(np.datetime_data(getattr(res, "subtype", res))[0], "ns")

    def test_promote_pandas_dtype_sparse_with_nullable_extension_preserves_nullability_and_commutativity(self):
        cases = (
            ("bool", pd.SparseDtype(bool, fill_value=False), pd.BooleanDtype(), pd.BooleanDtype()),
            ("int", pd.SparseDtype(np.int64, fill_value=0), pd.Int32Dtype(), pd.Int64Dtype()),
        )
        for label, sparse_dt, nullable_dt, expected in cases:
            with self.subTest(label=label, order="sparse_first"):
                self.assertEqual(promote_pandas_dtype(sparse_dt, nullable_dt), expected)
            with self.subTest(label=label, order="nullable_first"):
                self.assertEqual(promote_pandas_dtype(nullable_dt, sparse_dt), expected)

    def test_cast_pandas_bool_handles_numeric_categorical_and_sparse_object_strings(self):
        with self.subTest("numeric_categorical"):
            df = pd.DataFrame({"b": pd.Categorical([2.0, 0.0, None])})
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(res.iloc[0], True)
            self.assertEqual(res.iloc[1], False)
            self.assertTrue(pd.isna(res.iloc[2]))

        with self.subTest("sparse_object_strings"):
            df = pd.DataFrame({"b": pd.Series(["true", "false"], dtype=pd.SparseDtype(object))})
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(list(res), [True, False])

    def test_out_of_64bit_range_python_ints_do_not_map_to_overflowing_64bit_int_types(self):
        for label, value in (
            ("above_uint64_max", 2**64),
            ("below_int64_min", -(2**63) - 1),
        ):
            with self.subTest(target="columns_to_types_from_df", label=label):
                df = pd.DataFrame({"big": pd.Series([value], dtype=object)})
                inferred = columns_to_types_from_df(df)["big"]
                self.assertNotIn(inferred.this, exp.DataType.INTEGER_TYPES)

            with self.subTest(target="merge_schema_dfs", label=label):
                df1 = pd.DataFrame({"big": pd.Series([value], dtype=object)})
                df2 = pd.DataFrame({"big": pd.Series([None], dtype=object)})
                merged = merge_schema_dfs([df1, df2])
                self.assertFalse(pd.api.types.is_integer_dtype(merged["big"].dtype))

    def test_get_spark_schema_from_pandas_handles_period_and_interval_extension_types(self):
        for label, col_name, values in (
            ("period", "p", pd.period_range("2020-01", periods=2, freq="M")),
            ("interval", "iv", pd.interval_range(0, 2)),
        ):
            with self.subTest(label=label):
                df = pd.DataFrame({col_name: values})
                schema = DataFrameConverter._get_spark_schema_from_pandas(df)
                self.assertEqual([f.name for f in schema.fields], [col_name])

    def test_get_spark_schema_from_pandas_handles_sparse_dtypes(self):
        df = pd.DataFrame(
            {
                "si": pd.Series([1, 0, 2], dtype=pd.SparseDtype(np.int64, fill_value=0)),
                "so": pd.Series(["a", None, "b"], dtype=pd.SparseDtype(object)),
            }
        )
        schema = DataFrameConverter._get_spark_schema_from_pandas(df)
        self.assertEqual([f.name for f in schema.fields], ["si", "so"])
        self.assertIsInstance(schema["si"].dataType, pyspark_types.LongType)
        self.assertIsInstance(schema["so"].dataType, pyspark_types.StringType)

    def test_promote_pandas_dtype_does_not_treat_sparse_numpy_bytes_as_string(self):
        with self.subTest("sparse_bytes_with_string"):
            self.assertEqual(
                promote_pandas_dtype(pd.SparseDtype(np.dtype("S10")), pd.StringDtype()),
                np.dtype("object"),
            )
            self.assertEqual(
                promote_pandas_dtype(pd.StringDtype(), pd.SparseDtype(np.dtype("S10"))),
                np.dtype("object"),
            )

        with self.subTest("sparse_bytes_with_sparse_bytes"):
            res = promote_pandas_dtype(
                pd.SparseDtype(np.dtype("S10")),
                pd.SparseDtype(np.dtype("S20")),
            )
            self.assertNotIsInstance(res, pd.StringDtype)

    def test_promote_pandas_dtype_sparse_and_dense_numpy_dtypes_are_commutative(self):
        cases = (
            ("bool", pd.SparseDtype(bool, fill_value=False), np.dtype("bool")),
            ("int64", pd.SparseDtype(np.int64, fill_value=0), np.dtype("int64")),
            ("float64", pd.SparseDtype(np.float64), np.dtype("float64")),
            ("datetime64_ns", pd.SparseDtype(np.dtype("datetime64[ns]")), np.dtype("datetime64[ns]")),
            ("timedelta64_ns", pd.SparseDtype(np.dtype("timedelta64[ns]")), np.dtype("timedelta64[ns]")),
        )
        for label, sparse_dt, dense_dt in cases:
            with self.subTest(label=label):
                self.assertEqual(
                    promote_pandas_dtype(sparse_dt, dense_dt),
                    promote_pandas_dtype(dense_dt, sparse_dt),
                )

        with self.subTest("merge_schema_dfs_order_independent"):
            df_dense = pd.DataFrame({"x": pd.Series([1, 2], dtype="int64")})
            df_sparse = pd.DataFrame({"x": pd.Series([1, 0], dtype=pd.SparseDtype(np.int64, fill_value=0))})
            type_dense_first = columns_to_types_from_df(merge_schema_dfs([df_dense, df_sparse]))["x"]
            type_sparse_first = columns_to_types_from_df(merge_schema_dfs([df_sparse, df_dense]))["x"]
            self.assertEqual(type_dense_first, exp.DataType.build(exp.DataType.Type.BIGINT))
            self.assertEqual(type_dense_first, type_sparse_first)

    def test_cast_pandas_bool_handles_nullable_arrow_dictionary_int_and_sparse_unicode_strings(self):
        with self.subTest("nullable_arrow_dictionary_int"):
            df = pd.DataFrame(
                {"b": pd.Series([2, 0, None], dtype=pd.ArrowDtype(pa.dictionary(pa.int32(), pa.int64())))}
            )
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(res.iloc[0], True)
            self.assertEqual(res.iloc[1], False)
            self.assertTrue(pd.isna(res.iloc[2]))

        with self.subTest("sparse_unicode_strings_colliding_with_fill_value"):
            df = pd.DataFrame(
                {"b": pd.Series(["true", "1", "false"], dtype=pd.SparseDtype("<U5", fill_value="true"))}
            )
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(list(res), [True, True, False])

        with self.subTest("sparse_unicode_strings_empty_fill_value"):
            df = pd.DataFrame(
                {"b": pd.Series(["true", "false"], dtype=pd.SparseDtype("<U5", fill_value=""))}
            )
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(list(res), [True, False])

    def test_cast_pandas_float_and_double_handle_object_column_with_pd_na(self):
        for target_dtype, values in (
            ("double", [1.5, pd.NA]),
            ("float", ["1.5", pd.NA]),
        ):
            with self.subTest(target_dtype=target_dtype):
                df = pd.DataFrame({"x": pd.Series(values, dtype=object)})
                res = cast_pandas(df, "x", target_dtype)
                self.assertEqual(res.iloc[0], 1.5)
                self.assertTrue(pd.isna(res.iloc[1]))

    def test_get_spark_schema_from_pandas_handles_mixed_object_categorical(self):
        df = pd.DataFrame({"c": pd.Categorical([1, "a", None])})
        schema = DataFrameConverter._get_spark_schema_from_pandas(df)
        self.assertEqual([f.name for f in schema.fields], ["c"])
        self.assertIsInstance(schema["c"].dataType, pyspark_types.StringType)

    def test_promote_pandas_dtype_wider_sparse_with_narrower_dense_unwraps_to_dense(self):
        cases = (
            ("int", pd.SparseDtype(np.int64, fill_value=0), np.dtype("int32"), np.dtype("int64")),
            ("float", pd.SparseDtype(np.float64), np.dtype("float32"), np.dtype("float64")),
            ("datetime", pd.SparseDtype(np.dtype("datetime64[ns]")), np.dtype("datetime64[s]"), np.dtype("datetime64[ns]")),
            ("timedelta", pd.SparseDtype(np.dtype("timedelta64[ns]")), np.dtype("timedelta64[s]"), np.dtype("timedelta64[ns]")),
            ("datetime_and_arrow_date", pd.SparseDtype(np.dtype("datetime64[ns]")), pd.ArrowDtype(pa.date32()), np.dtype("datetime64[ns]")),
        )
        for label, sparse_dt, dense_dt, expected in cases:
            with self.subTest(label=label):
                self.assertEqual(promote_pandas_dtype(sparse_dt, dense_dt), expected)
                self.assertEqual(promote_pandas_dtype(dense_dt, sparse_dt), expected)

        with self.subTest("merge_schema_dfs_sparse_int64_with_dense_int32"):
            df_sparse = pd.DataFrame({"x": pd.Series([1, 0], dtype=pd.SparseDtype(np.int64, fill_value=0))})
            df_dense = pd.DataFrame({"x": pd.Series([1, 2], dtype="int32")})
            merged = merge_schema_dfs([df_sparse, df_dense])
            self.assertEqual(columns_to_types_from_df(merged)["x"], exp.DataType.build(exp.DataType.Type.BIGINT))

    def test_cast_pandas_handles_categorical_with_extension_categories(self):
        with self.subTest("string_categorical_to_double_no_nulls"):
            df = pd.DataFrame({"x": pd.Categorical(pd.Series(["1.5", "2.5"], dtype="string"))})
            res = cast_pandas(df, "x", "double")
            self.assertEqual(list(res), [1.5, 2.5])

        with self.subTest("string_categorical_to_double_with_null"):
            df = pd.DataFrame({"x": pd.Categorical(pd.Series(["1.5", None], dtype="string"))})
            res = cast_pandas(df, "x", "double")
            self.assertEqual(res.iloc[0], 1.5)
            self.assertTrue(pd.isna(res.iloc[1]))

        with self.subTest("int64_categorical_to_int64_no_nulls"):
            df = pd.DataFrame({"x": pd.Categorical(pd.Series([1, 2], dtype="Int64"))})
            res = cast_pandas(df, "x", "int64")
            self.assertEqual(list(res), [1, 2])

        with self.subTest("int64_categorical_to_bool_no_nulls"):
            df = pd.DataFrame({"b": pd.Categorical(pd.Series([2, 0], dtype="Int64"))})
            res = cast_pandas(df, "b", "bool")
            self.assertEqual(list(res), [True, False])

    def test_cast_pandas_nullable_interval_and_fractional_float_to_int(self):
        with self.subTest("nullable_int_to_interval"):
            df = pd.DataFrame({"x": pd.Series([1_000_000_000, None], dtype="Int64")})
            res = cast_pandas(df, "x", "interval")
            self.assertEqual(res.iloc[0], pd.Timedelta(seconds=1))
            self.assertTrue(pd.isna(res.iloc[1]))

        with self.subTest("fractional_float_with_nan_to_bigint"):
            df = pd.DataFrame({"x": pd.Series([1.5, np.nan], dtype="float64")})
            res = cast_pandas(df, "x", "bigint")
            self.assertEqual(res.iloc[0], 1)
            self.assertTrue(pd.isna(res.iloc[1]))

    def test_cast_pandas_fractional_object_categorical_and_decimal_with_nulls_to_int(self):
        with self.subTest("object_float_with_null"):
            df = pd.DataFrame({"x": pd.Series([1.5, None], dtype=object)})
            res = cast_pandas(df, "x", "bigint")
            self.assertEqual(res.iloc[0], 1)
            self.assertTrue(pd.isna(res.iloc[1]))

        with self.subTest("float_categorical_with_null"):
            df = pd.DataFrame({"x": pd.Categorical([1.5, 2.5, None])})
            res = cast_pandas(df, "x", "bigint")
            self.assertEqual(res.iloc[0], 1)
            self.assertEqual(res.iloc[1], 2)
            self.assertTrue(pd.isna(res.iloc[2]))

        with self.subTest("arrow_decimal_with_null"):
            df = pd.DataFrame(
                {"x": pd.Series([decimal.Decimal("1.5"), None], dtype=pd.ArrowDtype(pa.decimal128(10, 2)))}
            )
            res = cast_pandas(df, "x", "bigint")
            self.assertEqual(res.iloc[0], 1)
            self.assertTrue(pd.isna(res.iloc[1]))

    def test_cast_pandas_sparse_float_to_interval(self):
        df = pd.DataFrame({"x": pd.Series([1_000_000_000.0, np.nan], dtype=pd.SparseDtype(np.float64))})
        res = cast_pandas(df, "x", "interval")
        self.assertEqual(res.iloc[0], pd.Timedelta(seconds=1))
        self.assertTrue(pd.isna(res.iloc[1]))


if __name__ == "__main__":
    unittest.main()
