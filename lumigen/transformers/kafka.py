from __future__ import annotations
import typing as t

import json
import uuid
import pyspark.sql
from pyspark.sql.functions import col, coalesce, from_json, row_number, when
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType, LongType
import numpy as np
import pandas as pd

if t.TYPE_CHECKING:
    from core._typing import DataFrameType

from transformers.base import AbstractTransformerDecorator
from utils.errors import InvalidParameterError, MissingColumnError, UnsupportedDataFrameError


_PAYLOAD_COLUMNS = ("before", "after", "source", "op", "ts_ms", "ts_us", "ts_ns")


class DebeziumParser(AbstractTransformerDecorator):
    def transform(self, df, *args, **kwargs):
        """
        Parameters
        ----------
        df: A data frame of Debezium JSON messages.

        Returns
        -------
        A data frame with three columns `data`, `op`, `timestamp`
        """
        df = super().transform(df, *args, **kwargs)

        df = self.inline(df)
        if isinstance(df, pyspark.sql.DataFrame):
            df = df.withColumn("data",
                when(col("op")=='c', col("after"))
                .when(col("op")=='r', col("after"))
                .when(col("op")=='u', col("after"))
                .when(col("op")=='d', col("before"))
                .when(col("op")=='t', col("before"))
                .otherwise(None)
            )
            df = df.withColumn("timestamp",
                when(col("ts_ns").isNotNull(), col("ts_ns")/1_000_000_000)
                .when(col("ts_us").isNotNull(), col("ts_us")/1_000_000)
                .otherwise(col("ts_ms")/1_000)
                .cast("timestamp")
            )
            df = df.select("data", "op", "timestamp")
        elif isinstance(df, pd.DataFrame):
            if df.empty:
                return pd.DataFrame(
                    {
                        "data": pd.Series(dtype=object, index=df.index),
                        "op": pd.Series(dtype=object, index=df.index),
                        "timestamp": pd.Series(dtype="datetime64[ns]", index=df.index),
                    },
                    index=df.index,
                )

            data_vals = []
            for op, before, after in zip(df["op"], df["before"], df["after"]):
                if op in ("c", "r", "u"):
                    data_vals.append(after)
                elif op in ("d", "t"):
                    data_vals.append(before)
                else:
                    data_vals.append(None)

            ts_vals = []
            for ts_ns, ts_us, ts_ms in zip(df["ts_ns"], df["ts_us"], df["ts_ms"]):
                if pd.notna(ts_ns):
                    ts_vals.append(pd.Timestamp(int(ts_ns), unit="ns"))
                elif pd.notna(ts_us):
                    ts_vals.append(pd.Timestamp(int(ts_us), unit="us"))
                elif pd.notna(ts_ms):
                    ts_vals.append(pd.Timestamp(int(ts_ms), unit="ms"))
                else:
                    ts_vals.append(pd.NaT)

            df = pd.DataFrame(
                {
                    "data": pd.Series(data_vals, index=df.index, dtype=object),
                    "op": df["op"],
                    "timestamp": pd.Series(ts_vals, index=df.index, dtype="datetime64[ns]"),
                },
                index=df.index,
            )
        else:
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        return df
    
    def inline(self, df: DataFrameType):
        if not isinstance(df, (pyspark.sql.DataFrame, pd.DataFrame)):
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        if "value" not in df.columns:
            raise MissingColumnError("Column `value` is required.")

        if isinstance(df, pyspark.sql.DataFrame):
            df = df.selectExpr("CAST(value AS STRING) as value")
            event_schema = StructType([
                StructField("schema", StringType(), True),
                StructField("payload", StringType(), True)
            ])
            df = df.withColumn("event", from_json(col("value"), event_schema))
            df = df.select(coalesce(col("event.payload"), col("value")).alias("value"))

            payload_schema = StructType([
                StructField("before", StringType(), True),
                StructField("after", StringType(), True),
                StructField("source", StringType(), True),
                StructField("op", StringType(), False),
                StructField("ts_ms", LongType(), False),
                StructField("ts_us", LongType(), True),
                StructField("ts_ns", LongType(), True),
            ])
            df = df.select(from_json(col("value"), payload_schema).alias("payload"))
            df = df.select(col("payload.*"))
        elif isinstance(df, pd.DataFrame):
            def get_payload(value: t.Any) -> t.Dict[str, t.Any]:
                if value is None or value is pd.NA or value is pd.NaT or (
                    isinstance(value, (float, np.floating)) and np.isnan(value)
                ):
                    return {k: None for k in _PAYLOAD_COLUMNS}
                if isinstance(value, (bytes, bytearray, memoryview)):
                    text = bytes(value).decode("utf-8")
                elif isinstance(value, str):
                    text = value
                else:
                    text = str(value)

                if not text.strip():
                    return {k: None for k in _PAYLOAD_COLUMNS}

                event = json.loads(text)
                if not isinstance(event, dict):
                    return {k: None for k in _PAYLOAD_COLUMNS}
                payload = event["payload"] if "payload" in event else event
                if not isinstance(payload, dict):
                    return {k: None for k in _PAYLOAD_COLUMNS}
                return {k: payload.get(k) for k in _PAYLOAD_COLUMNS}

            records = [get_payload(x) for x in df["value"]]
            result = pd.DataFrame(records, columns=list(_PAYLOAD_COLUMNS), index=df.index)
            for ts_col in ("ts_ms", "ts_us", "ts_ns"):
                result[ts_col] = pd.Series([r[ts_col] for r in records], index=df.index, dtype="Int64")
            df = result
        
        return df
    

class CDCDeduplicator(AbstractTransformerDecorator):
    def transform(self, df: DataFrameType, key: t.List[str], priority: t.Optional[str]="timestamp", *args, **kwargs):
        """
        Parameters
        ----------
        df: A data frame of CDC messages.
        key: List of columns to use for duplicate comparison.
        priority: One row having the highest value in this column will be kept and the rest of duplicate rows will be removed.
        """
        df = super().transform(df, *args, **kwargs)

        if not isinstance(df, (pyspark.sql.DataFrame, pd.DataFrame)):
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        if "op" not in df.columns:
            raise MissingColumnError("Column `op` is required.")
        if not key:
            raise InvalidParameterError("`key` must contain at least one column.")
        for k in key:
            if k not in df.columns:
                raise MissingColumnError(f"Key column `{k}` is missing.")
        if priority is not None and priority not in df.columns:
            raise MissingColumnError(f"Priority column `{priority}` is missing.")

        if isinstance(df, pyspark.sql.DataFrame):
            op_order = (
                when(col("op")=='t', 0)
                    .when(col("op")=='d', 1).when(col("op")=='u', 2).when(col("op")=='c', 3)
                    .otherwise(4)
            )
            orderBy_cols = [op_order]
            if priority is not None:
                orderBy_cols.insert(0, col(f"`{priority.replace('`', '``')}`").desc())
            w = Window.partitionBy(*[col(f"`{k.replace('`', '``')}`") for k in key]).orderBy(*orderBy_cols)
            rownum_col = f"__lumigen_cdc_rownum_{uuid.uuid4().hex}"
            df = df.withColumn(rownum_col, row_number().over(w))
            df = df.filter(col(rownum_col) == 1)
            df = df.drop(rownum_col)
        elif isinstance(df, pd.DataFrame):
            work = df.copy()
            op_priority_col = f"__lumigen_cdc_op_priority_{uuid.uuid4().hex}"
            work[op_priority_col] = (
                work["op"].map({"t": 0, "d": 1, "u": 2, "c": 3}).fillna(4).astype("int64")
            )
            sort_cols = ([priority] if priority is not None else []) + [op_priority_col]
            ascending = ([False] if priority is not None else []) + [True]
            df = (
                work.sort_values(sort_cols, ascending=ascending, kind="mergesort")
                .drop_duplicates(subset=key, keep="first")
                .drop(columns=[op_priority_col])
            )

        return df