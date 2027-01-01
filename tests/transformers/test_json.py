import json
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
import pyspark.sql as pyspark_sql

from transformers.json import JSONFlattener
from utils.errors import UnsupportedDataFrameError


class TestJSONFlattenerPandas(unittest.TestCase):
    def test_flattens_json_string_column(self):
        df = pd.DataFrame(
            {
                "id": [1, 2],
                "payload": [
                    '{"name": "alice", "age": 30}',
                    '{"name": "bob", "age": 25}',
                ],
            }
        )
        schema = [
            {"name": "name", "data_type": "string"},
            {"name": "age", "data_type": "int"},
        ]

        res = JSONFlattener().transform(df, column="payload", schema_type=schema, in_place=True)

        self.assertNotIn("payload", res.columns)
        self.assertEqual(
            res.to_dict("records"),
            [
                {"id": 1, "name": "alice", "age": 30},
                {"id": 2, "name": "bob", "age": 25},
            ],
        )

    def test_preserves_row_alignment_with_non_default_index(self):
        df = pd.DataFrame(
            {"k": ["r1", "r2"], "payload": [{"a": 10}, {"a": 20}]},
            index=[1, 3],
        )
        res = JSONFlattener().transform(
            df.copy(),
            column="payload",
            schema_type=[{"name": "a", "data_type": "int"}],
        )

        self.assertEqual(res["k"].tolist(), ["r1", "r2"])
        self.assertEqual(res["a"].tolist(), [10, 20])

    def test_handles_null_rows_in_json_column(self):
        df = pd.DataFrame({"id": [1, 2], "payload": [{"a": 10}, None]})
        schema = [{"name": "a", "data_type": "int", "default_value": 0}]

        res = JSONFlattener().transform(df, column="payload", schema_type=schema)

        self.assertEqual([int(v) for v in res["a"]], [10, 0])

    def test_in_place_does_not_mutate_input_dataframe(self):
        df = pd.DataFrame({"id": [1], "payload": [{"a": 10}]})

        JSONFlattener().transform(
            df,
            column="payload",
            schema_type=[{"name": "a", "data_type": "int"}],
            in_place=True,
        )

        self.assertIn("payload", df.columns)
        self.assertEqual(df["payload"].tolist(), [{"a": 10}])

    def test_missing_schema_field_in_batch_and_empty_dataframe(self):
        schema = [
            {"name": "a", "data_type": "int"},
            {"name": "opt", "data_type": "string", "default_value": "N/A"},
        ]

        with self.subTest("missing_optional_field"):
            df = pd.DataFrame({"payload": [{"a": 1}, {"a": 2}]})
            res = JSONFlattener().transform(df, column="payload", schema_type=schema)
            self.assertIn("opt", res.columns)
            self.assertEqual(res["opt"].tolist(), ["N/A", "N/A"])

        with self.subTest("empty_dataframe"):
            df_empty = pd.DataFrame({"payload": pd.Series([], dtype=object)})
            res_empty = JSONFlattener().transform(df_empty, column="payload", schema_type=schema)
            self.assertEqual(len(res_empty), 0)
            self.assertIn("a", res_empty.columns)
            self.assertIn("opt", res_empty.columns)

    def test_overlapping_column_name_overwrites_instead_of_crashing(self):
        df = pd.DataFrame({"id": [99], "payload": [{"id": 1, "name": "alice"}]})
        schema = [
            {"name": "id", "data_type": "int"},
            {"name": "name", "data_type": "string"},
        ]

        res = JSONFlattener().transform(df, column="payload", schema_type=schema)

        self.assertEqual(res["id"].tolist(), [1])
        self.assertEqual(res["name"].tolist(), ["alice"])

    def test_complex_default_values_list_and_dict(self):
        with self.subTest("list_default"):
            df = pd.DataFrame({"payload": [{"x": None}, {"x": ["x"]}]})
            res = JSONFlattener().transform(
                df,
                column="payload",
                schema_type=[{"name": "x", "data_type": "array", "default_value": []}],
            )
            self.assertEqual(res["x"].tolist(), [[], ["x"]])

        with self.subTest("dict_default"):
            df = pd.DataFrame({"payload": [{"x": None}, {"x": {"a": "1"}}]})
            res = JSONFlattener().transform(
                df,
                column="payload",
                schema_type=[{"name": "x", "data_type": "map", "default_value": {"k": "v"}}],
            )
            self.assertEqual(res["x"].tolist(), [{"k": "v"}, {"a": "1"}])

    def test_reused_instance_does_not_skip_casting_with_stale_columns_to_types(self):
        flattener = JSONFlattener()
        schema = [{"name": "a", "data_type": "int"}]

        batch1 = pd.DataFrame({"payload": [{"a": 1}]})
        batch2 = pd.DataFrame({"payload": [{"a": "42"}]})

        flattener.transform(batch1, column="payload", schema_type=schema)
        res2 = flattener.transform(batch2, column="payload", schema_type=schema)

        self.assertTrue(pd.api.types.is_integer_dtype(res2["a"].dtype))
        self.assertEqual(res2["a"].tolist(), [42])

    def test_projects_only_declared_schema_fields(self):
        df = pd.DataFrame({"id": [1], "payload": [{"a": 10, "undeclared_extra": 999}]})
        schema = [{"name": "a", "data_type": "int"}]

        res = JSONFlattener().transform(df, column="payload", schema_type=schema)

        self.assertNotIn("undeclared_extra", res.columns)
        self.assertEqual(list(res.columns), ["id", "a"])

    def test_unsupported_dataframe_raises_unsupported_dataframe_error(self):
        with self.assertRaises(UnsupportedDataFrameError):
            JSONFlattener().transform({"payload": []}, column="payload", schema_type=[])

    def test_nested_object_and_array_cast_to_string_emit_valid_json_and_support_chained_flattening(self):
        df = pd.DataFrame(
            {
                "id": [1, 2],
                "payload": [
                    '{"user": {"name": "alice", "active": true}, "tags": ["a", "b"]}',
                    '{"user": null, "tags": null}',
                ],
            }
        )
        schema1 = [
            {"name": "user", "data_type": "string"},
            {"name": "tags", "data_type": "string"},
        ]

        res1 = JSONFlattener().transform(df, column="payload", schema_type=schema1)

        self.assertEqual(json.loads(res1["user"].iloc[0]), {"name": "alice", "active": True})
        self.assertEqual(json.loads(res1["tags"].iloc[0]), ["a", "b"])
        self.assertTrue(pd.isna(res1["user"].iloc[1]))

        schema2 = [
            {"name": "name", "data_type": "string"},
            {"name": "active", "data_type": "boolean"},
        ]
        res2 = JSONFlattener().transform(res1, column="user", schema_type=schema2)
        self.assertEqual(res2["name"].iloc[0], "alice")
        self.assertIs(bool(res2["active"].iloc[0]), True)


class TestJSONFlattenerSpark(unittest.TestCase):
    def _make_mock_spark_df(self, columns):
        mock_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_df.columns = list(columns)
        mock_df.withColumn.return_value = mock_df
        mock_df.select.return_value = mock_df
        mock_df.drop.return_value = mock_df
        return mock_df

    def test_spark_falsy_default_values_apply_coalesce(self):
        mock_df = self._make_mock_spark_df(["payload"])
        schema = [
            {"name": "count", "data_type": "int", "default_value": 0},
            {"name": "active", "data_type": "boolean", "default_value": False},
            {"name": "label", "data_type": "string", "default_value": ""},
        ]

        with (
            patch("transformers.json.from_json", return_value=MagicMock()),
            patch("transformers.json.col", side_effect=lambda name: MagicMock(name=name)),
            patch("transformers.json.coalesce", return_value=MagicMock()) as mock_coalesce,
            patch("transformers.json.Literal.build_spark_instance", return_value=MagicMock()) as mock_build_lit,
            patch.object(JSONFlattener, "_build_spark_struct", return_value=MagicMock()),
        ):
            JSONFlattener().transform(mock_df, column="payload", schema_type=schema)

        self.assertEqual(mock_coalesce.call_count, 3)
        self.assertEqual(mock_build_lit.call_count, 3)

    def test_spark_in_place_does_not_drop_extracted_field_with_same_name_as_column(self):
        mock_df = self._make_mock_spark_df(["data"])
        schema = [
            {"name": "data", "data_type": "string"},
            {"name": "id", "data_type": "int"},
        ]

        with (
            patch("transformers.json.from_json", return_value=MagicMock()),
            patch("transformers.json.col", side_effect=lambda name: MagicMock(name=name)),
            patch.object(JSONFlattener, "_build_spark_struct", return_value=MagicMock()),
        ):
            JSONFlattener().transform(mock_df, column="data", schema_type=schema, in_place=True)

        mock_df.drop.assert_not_called()

    def test_spark_reused_instance_rebuilds_struct_when_schema_type_changes(self):
        flattener = JSONFlattener()
        mock_df1 = self._make_mock_spark_df(["payload"])
        mock_df2 = self._make_mock_spark_df(["payload"])
        schema1 = [{"name": "a", "data_type": "int"}]
        schema2 = [{"name": "b", "data_type": "string"}]
        struct1 = MagicMock(name="struct1")
        struct2 = MagicMock(name="struct2")

        with (
            patch("transformers.json.from_json", return_value=MagicMock()) as mock_from_json,
            patch("transformers.json.col", side_effect=lambda name: MagicMock(name=name)),
            patch.object(JSONFlattener, "_build_spark_struct", side_effect=[struct1, struct2]) as mock_build_struct,
        ):
            flattener.transform(mock_df1, column="payload", schema_type=schema1)
            flattener.transform(mock_df2, column="payload", schema_type=schema2)

        self.assertEqual(mock_build_struct.call_count, 2)
        self.assertIs(mock_from_json.call_args_list[1].args[1], struct2)

    def test_spark_dotted_column_and_field_names_are_backtick_quoted(self):
        mock_df = self._make_mock_spark_df(["raw.json"])
        schema = [{"name": "user.name", "data_type": "string"}]

        with (
            patch("transformers.json.from_json", return_value=MagicMock()),
            patch("transformers.json.col", side_effect=lambda name: MagicMock(name=name)) as mock_col,
            patch.object(JSONFlattener, "_build_spark_struct", return_value=MagicMock()),
        ):
            JSONFlattener().transform(mock_df, column="raw.json", schema_type=schema)

        called_cols = [c.args[0] for c in mock_col.call_args_list]
        self.assertNotIn("raw.json.user.name", called_cols)
        self.assertIn("`raw.json`.`user.name`", called_cols)


if __name__ == "__main__":
    unittest.main()
