import decimal
import unittest
from unittest.mock import patch

from fsspec.implementations.memory import MemoryFileSystem
import pandas as pd
import pyarrow as pa
import pyarrow.orc as orc

from engines.fs.handlers.orc import ORCFileHandler
from engines.fs.request_parser import FileOptions


class TestORCFileHandler(unittest.TestCase):
    def setUp(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]
        self.mfs = MemoryFileSystem()
        self.handler = ORCFileHandler()

    def tearDown(self) -> None:
        MemoryFileSystem.store.clear()
        MemoryFileSystem.pseudo_dirs[:] = [""]

    def test_orc_write_read_and_all_supported_compression_codecs(self):
        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        for codec in ("uncompressed", "snappy", "zlib", "lz4", "zstd"):
            with self.subTest(codec=codec):
                path = f"/data_{codec}.orc"
                self.handler.write(self.mfs, df, path, FileOptions(compression_codec=codec), "_metadata_")
                out = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(out["a"].tolist(), [1, 2])
                self.assertEqual(out["b"].tolist(), ["x", "y"])

    def test_orc_describe_zero_row_and_complex_types_from_footer_only(self):
        tbl = pa.table({
            "d": pa.array([], type=pa.date32()),
            "dec": pa.array([], type=pa.decimal128(10, 2)),
            "bin": pa.array([], type=pa.binary()),
            "lst": pa.array([], type=pa.list_(pa.int64())),
            "mp": pa.array([], type=pa.map_(pa.string(), pa.int64())),
        })
        with self.mfs.open("/empty_complex.orc", "wb") as f:
            orc.write_table(tbl, f)

        with patch.object(orc.ORCFile, "read_stripe", side_effect=AssertionError("Should read footer only")):
            desc = self.handler.describe(self.mfs, "/empty_complex.orc", FileOptions(), "_metadata_")

        self.assertEqual(list(desc.columns), ["d", "dec", "bin", "lst", "mp"])
        self.assertEqual(desc["d"].dtype, pd.ArrowDtype(pa.date32()))
        self.assertEqual(desc["dec"].dtype, pd.ArrowDtype(pa.decimal128(10, 2)))

    def test_orc_append_widens_numeric_and_decimal_and_preserves_compression(self):
        dec_df = pd.DataFrame({
            "d": pd.Series(pa.array([decimal.Decimal("1.23")], type=pa.decimal128(10, 2)), dtype=pd.ArrowDtype(pa.decimal128(10, 2)))
        })
        self.handler.write(self.mfs, dec_df, "/dec_i64.orc", FileOptions(compression_codec="zstd"), "_metadata_")
        self.handler.append(self.mfs, pd.DataFrame({"d": pd.array([1, 2], dtype="int64")}), "/dec_i64.orc", None, "_metadata_")

        with self.mfs.open("/dec_i64.orc", "rb") as f:
            self.assertEqual(orc.ORCFile(f).compression, "ZSTD")
        out = pd.concat(list(self.handler.read(self.mfs, "/dec_i64.orc", None, "_metadata_")), ignore_index=True)
        self.assertEqual(out["d"].tolist(), [decimal.Decimal("1.23"), decimal.Decimal("1.00"), decimal.Decimal("2.00")])

    def test_orc_append_matching_schema_and_small_uint64_use_fast_streaming_path(self):
        self.handler.write(self.mfs, pd.DataFrame({"a": [1, 2]}), "/fast.orc", FileOptions(), "_metadata_")
        with patch("engines.fs.handlers.orc.orc.read_table", side_effect=AssertionError("Should stream stripes")):
            self.handler.append(self.mfs, pd.DataFrame({"a": [3, 4]}), "/fast.orc", FileOptions(), "_metadata_")
        out = pd.concat(list(self.handler.read(self.mfs, "/fast.orc", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(out["a"].tolist(), [1, 2, 3, 4])

        big_val = 2**63 + 5
        self.handler.write(self.mfs, pd.DataFrame({"u": pd.Series([big_val], dtype="uint64")}), "/u64_fast.orc", FileOptions(), "_metadata_")
        with patch("engines.fs.handlers.orc.pa.unify_schemas", wraps=pa.unify_schemas) as mock_unify:
            self.handler.append(self.mfs, pd.DataFrame({"u": pd.Series([1, 2], dtype="uint64")}), "/u64_fast.orc", FileOptions(), "_metadata_")
            mock_unify.assert_not_called()
        out_u = pd.concat(list(self.handler.read(self.mfs, "/u64_fast.orc", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(out_u["u"].tolist(), [decimal.Decimal(big_val), decimal.Decimal(1), decimal.Decimal(2)])

    def test_orc_append_does_not_wipe_existing_file_on_transient_read_oserror(self):
        self.handler.write(self.mfs, pd.DataFrame({"a": [1]}), "/safe.orc", FileOptions(), "_metadata_")
        orig_open = self.mfs.open

        def failing_read(path, mode="rb", *args, **kwargs):
            if path == "/safe.orc" and "r" in mode:
                raise OSError("transient read failure")
            return orig_open(path, mode, *args, **kwargs)

        self.mfs.open = failing_read
        try:
            with self.assertRaises(OSError):
                self.handler.append(self.mfs, pd.DataFrame({"a": [2]}), "/safe.orc", FileOptions(), "_metadata_")
        finally:
            self.mfs.open = orig_open

        out = pd.concat(list(self.handler.read(self.mfs, "/safe.orc", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(out["a"].tolist(), [1])

    def test_orc_write_sanitizes_null_unsigned_float16_categorical_and_views(self):
        df = pd.DataFrame({
            "n": [None, None],
            "u8": pd.Series([1, 250], dtype="uint8"),
            "u16": pd.Series([1, 65000], dtype="uint16"),
            "u32": pd.Series([1, 4_000_000_000], dtype="uint32"),
            "f16": pd.Series([1.5, 2.5], dtype="float16"),
            "cat": pd.Categorical(["a", "b"]),
            "sv": pd.Series(pa.array(["x", "y"], type=pa.string_view()), dtype=pd.ArrowDtype(pa.string_view())),
            "bv": pd.Series(pa.array([b"p", b"q"], type=pa.binary_view()), dtype=pd.ArrowDtype(pa.binary_view())),
        })
        self.handler.write(self.mfs, df, "/san.orc", FileOptions(), "_metadata_")
        out = pd.concat(list(self.handler.read(self.mfs, "/san.orc", FileOptions(), "_metadata_")), ignore_index=True)
        self.assertEqual(len(out), 2)
        self.assertEqual(out["sv"].tolist(), ["x", "y"])
        self.assertEqual(out["bv"].tolist(), [b"p", b"q"])

    def test_orc_write_sanitizes_nested_types_decimal32_decimal64_and_list_view(self):
        cases = [
            ("list_null", pa.array([[None], None], type=pa.list_(pa.null()))),
            ("struct_dec32", pa.array([{"d": decimal.Decimal("9.99")}], type=pa.struct([("d", pa.decimal32(5, 2))]))),
            ("map_sorted", pa.array([[("a", 1)]], type=pa.map_(pa.string(), pa.uint8(), keys_sorted=True))),
            ("decimal32", pa.array([decimal.Decimal("1.23")], type=pa.decimal32(5, 2))),
            ("decimal64", pa.array([decimal.Decimal("12345.67")], type=pa.decimal64(10, 2))),
            ("list_view", pa.array([[1, 2], [3]], type=pa.list_view(pa.int64()))),
            ("large_list_view", pa.array([[4, 5], [6]], type=pa.large_list_view(pa.int64()))),
        ]
        for name, arr in cases:
            with self.subTest(case=name):
                df = pd.DataFrame({"c": pd.Series(arr, dtype=pd.ArrowDtype(arr.type))})
                path = f"/{name}.orc"
                self.handler.write(self.mfs, df, path, FileOptions(), "_metadata_")
                out = pd.concat(list(self.handler.read(self.mfs, path, FileOptions(), "_metadata_")), ignore_index=True)
                self.assertEqual(len(out), len(df))
