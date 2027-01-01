import json
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pyspark.sql as pyspark_sql

from transformers.kafka import CDCDeduplicator, DebeziumParser
from utils.errors import MissingColumnError, UnsupportedDataFrameError


class TestDebeziumParser(unittest.TestCase):
    def test_pandas_decodes_utf8_non_ascii_bytes_values(self):
        msg = json.dumps(
            {"op": "c", "ts_ms": 1700000000000, "after": {"name": "café 日本語"}},
            ensure_ascii=False,
        ).encode("utf-8")
        df = pd.DataFrame({"value": [msg]})

        res = DebeziumParser().transform(df)

        self.assertEqual(res["op"].tolist(), ["c"])
        self.assertEqual(res["data"].tolist(), [{"name": "café 日本語"}])

    def test_pandas_handles_none_tombstone_and_wrapped_null_payload(self):
        with self.subTest("none_tombstone"):
            df = pd.DataFrame(
                {
                    "value": pd.Series(
                        [b'{"op":"c","ts_ms":1700000000000,"after":{"id":1}}', None],
                        dtype=object,
                    )
                }
            )
            res = DebeziumParser().transform(df)
            self.assertEqual(len(res), 2)
            self.assertTrue(pd.isna(res["op"].iloc[1]))
            self.assertIsNone(res["data"].iloc[1])

        with self.subTest("wrapped_null_payload"):
            df = pd.DataFrame({"value": ['{"schema": {}, "payload": null}']})
            res = DebeziumParser().transform(df)
            self.assertEqual(len(res), 1)
            self.assertTrue(pd.isna(res["op"].iloc[0]))
            self.assertIsNone(res["data"].iloc[0])

    def test_pandas_does_not_mutate_input_dataframe(self):
        raw = '{"op": "c", "ts_ms": 1700000000000, "after": {"id": 1}}'
        df = pd.DataFrame({"value": [raw], "offset": [10]})

        DebeziumParser().transform(df)

        self.assertEqual(list(df.columns), ["value", "offset"])
        self.assertEqual(df["value"].tolist(), [raw])

    def test_pandas_empty_dataframe_returns_expected_columns(self):
        df = pd.DataFrame({"value": pd.Series([], dtype=object)})

        res = DebeziumParser().transform(df)

        self.assertEqual(len(res), 0)
        self.assertEqual(list(res.columns), ["data", "op", "timestamp"])

    def test_pandas_ts_us_without_ts_ms(self):
        df = pd.DataFrame(
            {"value": ['{"op": "c", "ts_us": 1700000000123456, "after": {"id": 1}}']}
        )

        res = DebeziumParser().transform(df)

        self.assertEqual(res["timestamp"].iloc[0], pd.Timestamp(1700000000123456, unit="us"))

    def test_pandas_ts_ns_preserves_nanosecond_precision(self):
        ts_ns = 1700000000123456789
        df = pd.DataFrame(
            {
                "value": [
                    json.dumps(
                        {
                            "op": "c",
                            "ts_ms": 1700000000123,
                            "ts_ns": ts_ns,
                            "after": {"id": 1},
                        }
                    )
                ]
            }
        )

        res = DebeziumParser().transform(df)

        self.assertEqual(res["timestamp"].iloc[0], pd.Timestamp(ts_ns, unit="ns"))

    def test_unsupported_dataframe_raises_unsupported_dataframe_error(self):
        with self.assertRaises(UnsupportedDataFrameError):
            DebeziumParser().transform({"value": []})

    def test_pandas_handles_empty_string_and_empty_bytes_as_null_row(self):
        valid = '{"op": "c", "ts_ms": 1700000000000, "after": {"id": 1}}'
        for label, empty_val in (("empty_str", ""), ("whitespace_str", "   "), ("empty_bytes", b"")):
            with self.subTest(label):
                df = pd.DataFrame({"value": pd.Series([valid, empty_val], dtype=object)})
                res = DebeziumParser().transform(df)
                self.assertEqual(len(res), 2)
                self.assertEqual(res["op"].iloc[0], "c")
                self.assertIsNone(res["data"].iloc[1])
                self.assertTrue(pd.isna(res["op"].iloc[1]))
                self.assertTrue(pd.isna(res["timestamp"].iloc[1]))


class TestCDCDeduplicator(unittest.TestCase):
    def test_pandas_preserves_rows_with_null_key_values(self):
        df = pd.DataFrame(
            {
                "id": [1, 1, None, None],
                "op": ["c", "u", "c", "d"],
                "timestamp": [1, 2, 1, 2],
            }
        )

        res = CDCDeduplicator().transform(df, key=["id"])

        self.assertEqual(len(res), 2)
        non_null_row = res[res["id"] == 1]
        null_row = res[res["id"].isna()]
        self.assertEqual(non_null_row["op"].tolist(), ["u"])
        self.assertEqual(null_row["op"].tolist(), ["d"])

    def test_pandas_duplicate_index_keeps_latest_row_and_does_not_crash(self):
        with self.subTest("identical_index_0_0"):
            df = pd.DataFrame(
                {"id": [1, 1], "op": ["c", "u"], "timestamp": [1, 2]},
                index=[0, 0],
            )
            res = CDCDeduplicator().transform(df, key=["id"])
            self.assertEqual(res.to_dict("records"), [{"id": 1, "op": "u", "timestamp": 2}])

        with self.subTest("concat_duplicate_index_0_1_0"):
            df = pd.concat(
                [
                    pd.DataFrame({"id": [1, 2], "op": ["c", "c"], "timestamp": [1, 1]}),
                    pd.DataFrame({"id": [1], "op": ["u"], "timestamp": [2]}),
                ]
            )
            res = CDCDeduplicator().transform(df, key=["id"])
            records = sorted(res.to_dict("records"), key=lambda r: r["id"])
            self.assertEqual(
                records,
                [
                    {"id": 1, "op": "u", "timestamp": 2},
                    {"id": 2, "op": "c", "timestamp": 1},
                ],
            )

    def test_pandas_does_not_mutate_input_and_preserves_existing_rownum_and_op_priority_columns(self):
        with self.subTest("plain_input_not_mutated"):
            df = pd.DataFrame({"id": [1, 1], "op": ["c", "u"], "timestamp": [1, 2]})
            CDCDeduplicator().transform(df, key=["id"])
            self.assertEqual(list(df.columns), ["id", "op", "timestamp"])

        with self.subTest("existing_user_columns_preserved"):
            df_user = pd.DataFrame(
                {
                    "id": [1],
                    "op": ["c"],
                    "timestamp": [1],
                    "rownum": [42],
                    "op_priority": ["high"],
                }
            )
            res = CDCDeduplicator().transform(df_user, key=["id"])
            self.assertEqual(
                res.to_dict("records"),
                [{"id": 1, "op": "c", "timestamp": 1, "rownum": 42, "op_priority": "high"}],
            )
            self.assertEqual(df_user["rownum"].tolist(), [42])
            self.assertEqual(df_user["op_priority"].tolist(), ["high"])

    def test_spark_preserves_existing_rownum_column(self):
        mock_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_df.columns = ["id", "op", "timestamp", "rownum"]
        mock_df.withColumn.return_value = mock_df
        mock_df.filter.return_value = mock_df
        mock_df.drop.return_value = mock_df

        with (
            patch("transformers.kafka.col", side_effect=lambda name: MagicMock(name=name)),
            patch("transformers.kafka.when", return_value=MagicMock()),
            patch("transformers.kafka.Window") as mock_window,
            patch("transformers.kafka.row_number", return_value=MagicMock()),
        ):
            mock_window.partitionBy.return_value.orderBy.return_value = MagicMock()
            CDCDeduplicator().transform(mock_df, key=["id"])

        self.assertNotEqual(mock_df.withColumn.call_args.args[0], "rownum")
        self.assertNotEqual(mock_df.drop.call_args.args[0], "rownum")

    def test_priority_none_deduplicates_by_op_priority_in_pandas_and_spark(self):
        with self.subTest("pandas"):
            df = pd.DataFrame({"id": [1, 1], "op": ["c", "d"]})
            res = CDCDeduplicator().transform(df, key=["id"], priority=None)
            self.assertEqual(res.to_dict("records"), [{"id": 1, "op": "d"}])

        with self.subTest("spark"):
            mock_df = MagicMock(spec=pyspark_sql.DataFrame)
            mock_df.columns = ["id", "op"]
            mock_df.withColumn.return_value = mock_df
            mock_df.filter.return_value = mock_df
            mock_df.drop.return_value = mock_df

            with (
                patch("transformers.kafka.col", side_effect=lambda name: MagicMock(name=name)) as mock_col,
                patch("transformers.kafka.when", return_value=MagicMock()),
                patch("transformers.kafka.Window") as mock_window,
                patch("transformers.kafka.row_number", return_value=MagicMock()),
            ):
                mock_window.partitionBy.return_value.orderBy.return_value = MagicMock()
                CDCDeduplicator().transform(mock_df, key=["id"], priority=None)

            for call in mock_col.call_args_list:
                self.assertIsNotNone(call.args[0])

    def test_unsupported_dataframe_and_missing_key_priority_raise_expected_errors(self):
        with self.subTest("unsupported_dataframe"):
            with self.assertRaises(UnsupportedDataFrameError):
                CDCDeduplicator().transform({"op": ["c"]}, key=["id"])

        df = pd.DataFrame({"id": [1], "op": ["c"], "timestamp": [1]})
        with self.subTest("missing_key_column"):
            with self.assertRaises(MissingColumnError):
                CDCDeduplicator().transform(df, key=["missing_key"])

        with self.subTest("missing_priority_column"):
            with self.assertRaises(MissingColumnError):
                CDCDeduplicator().transform(df, key=["id"], priority="missing_priority")

    def test_pandas_nullable_string_and_arrow_op_column_with_na(self):
        with self.subTest("pandas_string_dtype"):
            df = pd.DataFrame(
                {
                    "id": [1, 1],
                    "op": pd.Series(["c", pd.NA], dtype="string"),
                    "timestamp": [1, 1],
                }
            )
            res = CDCDeduplicator().transform(df, key=["id"])
            self.assertEqual(len(res), 1)
            self.assertEqual(res["op"].iloc[0], "c")

        with self.subTest("pyarrow_string_dtype"):
            df = pd.DataFrame(
                {
                    "id": [1, 1],
                    "op": pd.Series(["c", None], dtype=pd.ArrowDtype(pa.string())),
                    "timestamp": [1, 1],
                }
            )
            res = CDCDeduplicator().transform(df, key=["id"])
            self.assertEqual(len(res), 1)
            self.assertEqual(res["op"].iloc[0], "c")


if __name__ == "__main__":
    unittest.main()
