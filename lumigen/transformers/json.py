from __future__ import annotations
import copy
import json
import typing as t

from collections import OrderedDict
import numpy as np
import pyspark.sql
from pyspark.sql.functions import col, from_json, coalesce
from pyspark.sql.types import StructType, StructField
import pandas as pd
from sqlglot import exp

if t.TYPE_CHECKING:
    from core._typing import DataFrameType

from transformers.base import AbstractTransformerDecorator
from transformers.sql import Literal
from utils.errors import MissingColumnError, UnsupportedDataFrameError
from utils.dataset import columns_to_types_from_df, needs_conversion, cast_pandas, get_spark_data_type


def _quote_spark_ident(name: str) -> str:
    return f"`{name.replace('`', '``')}`"


def _is_missing(val: t.Any) -> bool:
    if val is None or val is pd.NA or val is pd.NaT:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    return False


def _parse_json_cell(val: t.Any) -> t.Dict[str, t.Any]:
    if _is_missing(val):
        return {}
    if isinstance(val, dict):
        return val
    if isinstance(val, (bytes, bytearray, memoryview)):
        val = bytes(val).decode("utf-8")
    if isinstance(val, str):
        if not val.strip():
            return {}
        parsed = json.loads(val)
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _extract_field(row: t.Dict[str, t.Any], field_name: str) -> t.Any:
    if field_name in row:
        return row[field_name]
    target = field_name.lower()
    for k, v in row.items():
        if str(k).lower() == target:
            return v
    return None


class JSONFlattener(AbstractTransformerDecorator):
    spark_struct: StructType = None
    _spark_struct_key: t.Optional[t.Tuple[t.Any, ...]] = None

    def transform(self, df: DataFrameType, column: str, schema_type: t.List[t.Dict[str, t.Any]], in_place: bool=True, *args, **kwargs):
        """
        Flatten a column in JSON format. Only one level of nesting is removed.

        Parameters
        ----------
        df: A data frame.
        column: a column in JSON format
        schema_type: schema when parsing the JSON column
        in_place: whether to remove the JSON format after flattening

        Returns
        -------
        A data frame with each added column corresponding to one field of the JSON value.
        """
        df = super().transform(df, *args, **kwargs)

        if not isinstance(df, (pyspark.sql.DataFrame, pd.DataFrame)):
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        if column not in df.columns:
            raise MissingColumnError(f"Column `{column}` is missing.")
        
        if isinstance(df, pyspark.sql.DataFrame):
            schema_key = tuple(
                (f["name"], f["data_type"], tuple(f.get("data_type_params") or ()))
                for f in schema_type
            )
            if self.spark_struct is None or self._spark_struct_key != schema_key:
                self.spark_struct = self._build_spark_struct(schema_type=schema_type)
                self._spark_struct_key = schema_key
            quoted_column = _quote_spark_ident(column)
            df = df.withColumn(column, from_json(col(quoted_column), self.spark_struct))

            col_map = OrderedDict((c, col(_quote_spark_ident(c))) for c in df.columns)
            schema_field_names = set()
            for field_schema in schema_type:
                field_name = field_schema["name"]
                schema_field_names.add(field_name)
                field_col = col(f"{quoted_column}.{_quote_spark_ident(field_name)}")
                if field_schema.get("default_value") is not None:
                    lit_instance = Literal.build_spark_instance(
                        field_schema["data_type"],
                        field_schema.get("data_type_params", []),
                        field_schema["default_value"],
                    )
                    field_col = coalesce(field_col, lit_instance)
                col_map[field_name] = field_col
            if in_place and column not in schema_field_names:
                col_map.pop(column, None)
            df = df.select([col_map[c].alias(c) for c in col_map])
        elif isinstance(df, pd.DataFrame):
            out = df.copy()
            parsed_rows = [_parse_json_cell(v) for v in out[column]]
            schema_field_names = {f["name"] for f in schema_type}
            if in_place and column not in schema_field_names:
                out = out.drop(columns=[column])

            for field_schema in schema_type:
                field_name = field_schema["name"]
                default_value = field_schema.get("default_value")
                is_mutable_default = isinstance(default_value, (list, dict, tuple, set, np.ndarray))
                values = []
                for row in parsed_rows:
                    val = _extract_field(row, field_name)
                    if _is_missing(val) and default_value is not None:
                        values.append(copy.deepcopy(default_value) if is_mutable_default else default_value)
                    else:
                        values.append(val)

                new_dtype = field_schema.get("data_type")
                is_text_target = (
                    new_dtype is not None
                    and exp.DataType.build(new_dtype).this in exp.DataType.TEXT_TYPES
                )
                if is_text_target:
                    values = [json.dumps(v) if isinstance(v, (dict, list)) else v for v in values]

                series = pd.Series(
                    values,
                    index=out.index,
                    dtype=object if (len(values) == 0 or is_mutable_default) else None,
                )
                out[field_name] = series

                if new_dtype is not None:
                    old_dtype = columns_to_types_from_df(out[[field_name]])[field_name]
                    if needs_conversion(old_dtype, new_dtype):
                        out[field_name] = cast_pandas(out, field_name, new_dtype)
            df = out

        return df
    
    def _build_spark_struct(self, schema_type: t.List[t.Dict[str, t.Any]]) -> StructType:
        schema_struct = []
        for field_schema in schema_type:
            data_type_instance = get_spark_data_type(field_schema["data_type"], field_schema.get("data_type_params", []))
            schema_struct.append(StructField(field_schema["name"], data_type_instance, True))
        return StructType(schema_struct)