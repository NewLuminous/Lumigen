from __future__ import annotations
import typing as t

from collections import defaultdict, OrderedDict
from functools import singledispatch, lru_cache
import datetime
import decimal
import numpy as np
import pandas as pd
import pyarrow as pa
import pyspark.sql
import pyspark.sql.types as pyspark_types
from pyspark.sql.pandas.types import from_arrow_schema
from pyspark.sql.functions import col, date_format
from sqlglot import exp

# pandas.DataFrame.iteritems has been deprecated: https://pandas.pydata.org/pandas-docs/version/1.5/reference/api/pandas.DataFrame.iteritems.html
if not hasattr(pd.DataFrame, "iteritems"):
    pd.DataFrame.iteritems = pd.DataFrame.items

if t.TYPE_CHECKING:
    from core._typing import DataFrameType

from utils import SQLIdentifierDict
from utils.parsing import extract_name_wo_params


@singledispatch
def is_batch_or_stream_empty(df: DataFrameType) -> bool:
    raise NotImplementedError(
        f"is_batch_or_stream_empty is not implemented for DataFrame type: {type(df).__name__}"
    )

@is_batch_or_stream_empty.register(pd.DataFrame)
def _(df: pd.DataFrame) -> bool:
    return df.empty

@is_batch_or_stream_empty.register(pyspark.sql.DataFrame)
def _(df: pyspark.sql.DataFrame) -> bool:
    if df.isStreaming:
        return False
    else:
        return df.isEmpty()

def get_columns_name(df: DataFrameType) -> t.List[str]:
    columns = None
    if isinstance(df, pd.DataFrame):
        columns = [c[0] for c in df.dtypes.items()]
    elif isinstance(df, pyspark.sql.DataFrame):
        columns = [c.name for c in df.schema]
    return columns

class DataFrameConverter:
    @staticmethod
    def _preprocess_spark_df(df: pyspark.sql.DataFrame) -> t.Tuple[pyspark.sql.DataFrame, t.Dict[str, t.List[str]]]:
        """
        Harmonizes Spark data types (Decimal, Timestamp) before converting to Pandas.
        """
        col_group_by_dtype = defaultdict(list)
        for column in df.dtypes:
            col_dtype = extract_name_wo_params(column[1])
            col_group_by_dtype[col_dtype].append(column[0])
            
        if col_group_by_dtype.get("decimal"):
            # There is no decimal data type in Pandas so convert all decimal data type to double type
            df = df.withColumns({c: col(c).cast(pyspark_types.DoubleType()) for c in col_group_by_dtype.get("decimal")})
        if col_group_by_dtype.get("timestamp"):
            # Set timestamp columns to string using date_format function
            df = df.withColumns({c: date_format(c, "yyyy-MM-dd HH:mm:ss.SSS") for c in col_group_by_dtype.get("timestamp")})
            
        return df, col_group_by_dtype

    @staticmethod
    def _postprocess_pandas_df(pdf: pd.DataFrame, col_group_by_dtype: t.Dict[str, t.List[str]]) -> pd.DataFrame:
        """
        Applies final type conversions (Binary, Timestamp, Structs) natively on the Pandas DataFrame.
        """
        for column_header in col_group_by_dtype.get("binary", []):
            pdf[column_header] = pdf[column_header].map(bytes, na_action="ignore")
        for column_header in col_group_by_dtype.get("timestamp", []):
            pdf[column_header] = pdf[column_header].astype("datetime64[ns]")
        for column_header in col_group_by_dtype.get("struct", []):
            pdf[column_header] = pdf[column_header].map(
                lambda x: t.cast("pyspark_types.Row", x).asDict(recursive=True) if hasattr(x, "asDict") else x,
                na_action="ignore"
            )
        return pdf

    @staticmethod
    def _coerce_mixed_object_column_to_str(series: pd.Series) -> pd.Series:
        return series.map(
            lambda x: None
            if (
                x is None
                or x is pd.NA
                or x is pd.NaT
                or (isinstance(x, (float, np.floating)) and x != x)
                or (isinstance(x, (np.datetime64, np.timedelta64)) and pd.isna(x))
            )
            else str(x)
        )

    @staticmethod
    def _get_spark_schema_from_pandas(df: pd.DataFrame) -> pyspark_types.StructType:
        """
        Infers a strict PySpark StructType schema from a Pandas DataFrame.
        """
        try:
            arrow_schema = pa.Schema.from_pandas(df, preserve_index=False)
        except Exception:
            # If PyArrow fails on sparse or mixed object columns (e.g. bytes + int), densify / coerce to str
            df_coerced = df.copy()
            for col_name in df_coerced.columns:
                if isinstance(df_coerced[col_name].dtype, pd.SparseDtype):
                    df_coerced[col_name] = df_coerced[col_name].sparse.to_dense()
            object_cols = t.cast("pd.DataFrame", df_coerced.select_dtypes(include=["object", "string"])).columns
            cat_cols = [c for c in df_coerced.columns if isinstance(df_coerced[c].dtype, pd.CategoricalDtype)]
            for col_name in list(object_cols) + cat_cols:
                try:
                    pa.Array.from_pandas(df_coerced[col_name])
                except Exception:
                    # Coerce problematic mixed-type object/categorical column to string
                    source_col = (
                        df_coerced[col_name].astype(object)
                        if isinstance(df_coerced[col_name].dtype, pd.CategoricalDtype)
                        else df_coerced[col_name]
                    )
                    df_coerced[col_name] = DataFrameConverter._coerce_mixed_object_column_to_str(
                        source_col
                    )
            arrow_schema = pa.Schema.from_pandas(df_coerced, preserve_index=False)

        def _arrow_type_to_spark(pa_type: pa.DataType) -> pyspark_types.DataType:
            if isinstance(pa_type, pa.ExtensionType):
                return _arrow_type_to_spark(pa_type.storage_type)
            if pa.types.is_dictionary(pa_type):
                return _arrow_type_to_spark(pa_type.value_type)
            if pa.types.is_null(pa_type):
                return pyspark_types.StringType()
            if pa.types.is_boolean(pa_type):
                return pyspark_types.BooleanType()
            if pa.types.is_int8(pa_type):
                return pyspark_types.ByteType()
            if pa.types.is_int16(pa_type) or pa.types.is_uint8(pa_type):
                return pyspark_types.ShortType()
            if pa.types.is_int32(pa_type) or pa.types.is_uint16(pa_type):
                return pyspark_types.IntegerType()
            if pa.types.is_int64(pa_type) or pa.types.is_uint32(pa_type):
                return pyspark_types.LongType()
            if pa.types.is_uint64(pa_type):
                return pyspark_types.DecimalType(20, 0)
            if pa.types.is_float16(pa_type) or pa.types.is_float32(pa_type):
                return pyspark_types.FloatType()
            if pa.types.is_float64(pa_type):
                return pyspark_types.DoubleType()
            if pa.types.is_decimal(pa_type):
                prec = min(38, pa_type.precision)
                scale = max(0, min(pa_type.scale, prec))
                return pyspark_types.DecimalType(prec, scale)
            if pa.types.is_string(pa_type) or pa.types.is_large_string(pa_type) or (
                hasattr(pa.types, "is_string_view") and pa.types.is_string_view(pa_type)
            ):
                return pyspark_types.StringType()
            if (
                pa.types.is_binary(pa_type)
                or pa.types.is_large_binary(pa_type)
                or pa.types.is_fixed_size_binary(pa_type)
                or (hasattr(pa.types, "is_binary_view") and pa.types.is_binary_view(pa_type))
            ):
                return pyspark_types.BinaryType()
            if pa.types.is_date(pa_type):
                return pyspark_types.DateType()
            if pa.types.is_time(pa_type):
                return pyspark_types.StringType()
            if pa.types.is_timestamp(pa_type):
                return pyspark_types.TimestampType()
            if pa.types.is_duration(pa_type):
                return pyspark_types.DayTimeIntervalType()
            if hasattr(pa.types, "is_interval") and pa.types.is_interval(pa_type):
                return pyspark_types.StringType()
            if (
                pa.types.is_list(pa_type)
                or pa.types.is_large_list(pa_type)
                or pa.types.is_fixed_size_list(pa_type)
                or (hasattr(pa.types, "is_list_view") and pa.types.is_list_view(pa_type))
                or (hasattr(pa.types, "is_large_list_view") and pa.types.is_large_list_view(pa_type))
            ):
                return pyspark_types.ArrayType(
                    _arrow_type_to_spark(pa_type.value_type),
                    pa_type.value_field.nullable,
                )
            if pa.types.is_map(pa_type):
                return pyspark_types.MapType(
                    _arrow_type_to_spark(pa_type.key_type),
                    _arrow_type_to_spark(pa_type.item_type),
                    pa_type.item_field.nullable,
                )
            if pa.types.is_struct(pa_type):
                return pyspark_types.StructType([
                    pyspark_types.StructField(f.name, _arrow_type_to_spark(f.type), f.nullable)
                    for f in pa_type
                ])
            return from_arrow_schema(pa.schema([pa.field("_", pa_type)])).fields[0].dataType

        # Spark does not accept NullType for columns containing actual data (or empty rows),
        # and PySpark 3.3.3 from_arrow_schema rejects nested structs and temporal arrays/maps.
        return pyspark_types.StructType([
            pyspark_types.StructField(f.name, _arrow_type_to_spark(f.type), f.nullable)
            for f in arrow_schema
        ])

    @staticmethod
    def to_spark(df: DataFrameType, spark: pyspark.sql.SparkSession) -> pyspark.sql.DataFrame:            
        if isinstance(df, pd.DataFrame):
            df_clean: pd.DataFrame = df.copy()
            if not df_clean.empty:
                for col_name in df_clean.columns:
                    if isinstance(df_clean[col_name].dtype, pd.SparseDtype):
                        df_clean[col_name] = df_clean[col_name].sparse.to_dense()
                object_cols = t.cast("pd.DataFrame", df_clean.select_dtypes(include=["object", "string"])).columns
                if not object_cols.empty:
                    df_clean[object_cols] = t.cast("pd.DataFrame", df_clean[object_cols]).replace({np.nan: None})
                cat_cols = [c for c in df_clean.columns if isinstance(df_clean[c].dtype, pd.CategoricalDtype)]
                for col_name in list(object_cols) + cat_cols:
                    try:
                        pa.Array.from_pandas(df_clean[col_name])
                    except Exception:
                        source_col = (
                            df_clean[col_name].astype(object)
                            if isinstance(df_clean[col_name].dtype, pd.CategoricalDtype)
                            else df_clean[col_name]
                        )
                        df_clean[col_name] = DataFrameConverter._coerce_mixed_object_column_to_str(
                            source_col
                        )

            spark_schema = DataFrameConverter._get_spark_schema_from_pandas(df_clean)
            if df_clean.empty:
                return spark.createDataFrame([], schema=spark_schema)
            else:
                return spark.createDataFrame(df_clean, schema=spark_schema)
            
        return df

    @staticmethod
    def to_pandas(df: DataFrameType) -> pd.DataFrame:
        if isinstance(df, pyspark.sql.DataFrame):
            df, col_group_by_dtype = DataFrameConverter._preprocess_spark_df(df)

            spark = df.sparkSession
            orig_arrow_setting = spark.conf.get("spark.sql.execution.arrow.pyspark.enabled", "false")
            try:
                # Enable PyArrow to eliminate Py4J JVM-to-Python serialization overhead
                spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
                df = df.toPandas()
            except Exception:
                spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "false")
                df = df.toPandas()
            finally:
                spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", orig_arrow_setting)

            df = DataFrameConverter._postprocess_pandas_df(df, col_group_by_dtype)
        
        return df

    @staticmethod
    def to_pandas_chunks(df: DataFrameType, chunk_size: int = 50_000) -> t.Iterator[pd.DataFrame]:
        """
        Streams a DataFrame in memory-safe Pandas chunks.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")

        if isinstance(df, pd.DataFrame):
            for i in range(0, len(df), chunk_size):
                yield df.iloc[i : i + chunk_size]

        elif isinstance(df, pyspark.sql.DataFrame):
            df, col_group_by_dtype = DataFrameConverter._preprocess_spark_df(df)

            columns = df.columns
            batch = []
            for row in df.toLocalIterator():
                batch.append(row)
                if len(batch) >= chunk_size:
                    chunk_pdf = pd.DataFrame(batch, columns=columns)
                    yield DataFrameConverter._postprocess_pandas_df(chunk_pdf, col_group_by_dtype)
                    batch = []
            if batch:
                chunk_pdf = pd.DataFrame(batch, columns=columns)
                yield DataFrameConverter._postprocess_pandas_df(chunk_pdf, col_group_by_dtype)
        
    @staticmethod
    def to_records(df: DataFrameType) -> t.List[t.Dict[str, t.Any]]:
        if isinstance(df, pyspark.sql.DataFrame):
            try:
                df = DataFrameConverter.to_pandas(df)
            except Exception as e:
                df = [row.asDict(recursive=True) for row in df.collect()]
            
        if isinstance(df, pd.DataFrame):
            pdf = df.copy()
            for col_name in pdf.columns:
                na_mask = pdf[col_name].isna()
                if na_mask.any():
                    pdf[col_name] = pdf[col_name].astype(object).where(~na_mask, None)
            return pdf.to_dict(orient="records")

        return df


_TYPE_MAPPINGS: t.Dict[t.Any, exp.DataType] = {
    # Python Native Types
    str: exp.DataType.build(exp.DataType.Type.TEXT),
    bytes: exp.DataType.build(exp.DataType.Type.BINARY),
    bytearray: exp.DataType.build(exp.DataType.Type.BINARY),
    datetime.date: exp.DataType.build(exp.DataType.Type.DATE),
    datetime.datetime: exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    datetime.time: exp.DataType.build(exp.DataType.Type.TIME),
    datetime.timedelta: exp.DataType.build(exp.DataType.Type.INTERVAL),
    decimal.Decimal: exp.DataType.build(exp.DataType.Type.DECIMAL),
    int: exp.DataType.build(exp.DataType.Type.BIGINT),
    float: exp.DataType.build(exp.DataType.Type.DOUBLE),
    bool: exp.DataType.build(exp.DataType.Type.BOOLEAN),
    list: exp.DataType.build(exp.DataType.Type.ARRAY),
    dict: exp.DataType.build(exp.DataType.Type.MAP),
    type(None): exp.DataType.build(exp.DataType.Type.NULL),

    # NumPy DType Classes
    np.dtypes.Int8DType: exp.DataType.build(exp.DataType.Type.TINYINT),
    np.dtypes.Int16DType: exp.DataType.build(exp.DataType.Type.SMALLINT),
    np.dtypes.Int32DType: exp.DataType.build(exp.DataType.Type.INT),
    np.dtypes.Int64DType: exp.DataType.build(exp.DataType.Type.BIGINT),
    np.dtypes.UInt8DType: exp.DataType.build(exp.DataType.Type.UTINYINT),
    np.dtypes.UInt16DType: exp.DataType.build(exp.DataType.Type.USMALLINT),
    np.dtypes.UInt32DType: exp.DataType.build(exp.DataType.Type.UINT),
    np.dtypes.UInt64DType: exp.DataType.build(exp.DataType.Type.UBIGINT),
    np.dtypes.Float16DType: exp.DataType.build(exp.DataType.Type.FLOAT),
    np.dtypes.Float32DType: exp.DataType.build(exp.DataType.Type.FLOAT),
    np.dtypes.Float64DType: exp.DataType.build(exp.DataType.Type.DOUBLE),
    np.dtypes.Complex64DType: exp.DataType.build(exp.DataType.Type.USERDEFINED),
    np.dtypes.Complex128DType: exp.DataType.build(exp.DataType.Type.USERDEFINED),
    np.dtypes.ObjectDType: exp.DataType.build(exp.DataType.Type.TEXT),
    np.dtypes.BytesDType: exp.DataType.build(exp.DataType.Type.BINARY),
    np.dtypes.StrDType: exp.DataType.build(exp.DataType.Type.TEXT),
    np.dtypes.StringDType: exp.DataType.build(exp.DataType.Type.TEXT),
    np.dtypes.BoolDType: exp.DataType.build(exp.DataType.Type.BOOLEAN),
    np.dtypes.DateTime64DType: exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    np.dtypes.TimeDelta64DType: exp.DataType.build(exp.DataType.Type.INTERVAL),
    np.dtypes.IntDType: exp.DataType.build(exp.DataType.Type.INT),
    np.dtypes.UIntDType: exp.DataType.build(exp.DataType.Type.UINT),
    np.dtypes.LongDType: exp.DataType.build(exp.DataType.Type.BIGINT),
    np.dtypes.ULongDType: exp.DataType.build(exp.DataType.Type.UBIGINT),
    np.dtypes.LongLongDType: exp.DataType.build(exp.DataType.Type.BIGINT),
    np.dtypes.ULongLongDType: exp.DataType.build(exp.DataType.Type.UBIGINT),
    np.dtypes.LongDoubleDType: exp.DataType.build(exp.DataType.Type.DOUBLE),
    np.dtypes.CLongDoubleDType: exp.DataType.build(exp.DataType.Type.USERDEFINED),
    np.dtypes.VoidDType: exp.DataType.build(exp.DataType.Type.NULL),
    np.ndarray: exp.DataType.build(exp.DataType.Type.ARRAY),

    # NumPy DType Instances
    np.dtype("int8"): exp.DataType.build(exp.DataType.Type.TINYINT),
    np.dtype("int16"): exp.DataType.build(exp.DataType.Type.SMALLINT),
    np.dtype("int32"): exp.DataType.build(exp.DataType.Type.INT),
    np.dtype("int64"): exp.DataType.build(exp.DataType.Type.BIGINT),
    np.dtype("uint8"): exp.DataType.build(exp.DataType.Type.UTINYINT),
    np.dtype("uint16"): exp.DataType.build(exp.DataType.Type.USMALLINT),
    np.dtype("uint32"): exp.DataType.build(exp.DataType.Type.UINT),
    np.dtype("uint64"): exp.DataType.build(exp.DataType.Type.UBIGINT),
    np.dtype("float16"): exp.DataType.build(exp.DataType.Type.FLOAT),
    np.dtype("float32"): exp.DataType.build(exp.DataType.Type.FLOAT),
    np.dtype("float64"): exp.DataType.build(exp.DataType.Type.DOUBLE),
    np.dtype("O"): exp.DataType.build(exp.DataType.Type.TEXT),
    np.dtype("bool"): exp.DataType.build(exp.DataType.Type.BOOLEAN),
    np.dtype("datetime64"): exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    np.dtype("datetime64[D]"): exp.DataType.build(exp.DataType.Type.DATE),
    np.dtype("datetime64[s]"): exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    np.dtype("datetime64[ms]"): exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    np.dtype("datetime64[us]"): exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    np.dtype("datetime64[ns]"): exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    np.dtype("timedelta64"): exp.DataType.build(exp.DataType.Type.INTERVAL),
    np.dtype("timedelta64[s]"): exp.DataType.build(exp.DataType.Type.INTERVAL),
    np.dtype("timedelta64[ms]"): exp.DataType.build(exp.DataType.Type.INTERVAL),
    np.dtype("timedelta64[us]"): exp.DataType.build(exp.DataType.Type.INTERVAL),
    np.dtype("timedelta64[ns]"): exp.DataType.build(exp.DataType.Type.INTERVAL),

    # Pandas Extension Types (Classes & Instances)
    pd.Int8Dtype: exp.DataType.build(exp.DataType.Type.TINYINT),
    pd.Int8Dtype(): exp.DataType.build(exp.DataType.Type.TINYINT),
    pd.Int16Dtype: exp.DataType.build(exp.DataType.Type.SMALLINT),
    pd.Int16Dtype(): exp.DataType.build(exp.DataType.Type.SMALLINT),
    pd.Int32Dtype: exp.DataType.build(exp.DataType.Type.INT),
    pd.Int32Dtype(): exp.DataType.build(exp.DataType.Type.INT),
    pd.Int64Dtype: exp.DataType.build(exp.DataType.Type.BIGINT),
    pd.Int64Dtype(): exp.DataType.build(exp.DataType.Type.BIGINT),
    pd.UInt8Dtype: exp.DataType.build(exp.DataType.Type.UTINYINT),
    pd.UInt8Dtype(): exp.DataType.build(exp.DataType.Type.UTINYINT),
    pd.UInt16Dtype: exp.DataType.build(exp.DataType.Type.USMALLINT),
    pd.UInt16Dtype(): exp.DataType.build(exp.DataType.Type.USMALLINT),
    pd.UInt32Dtype: exp.DataType.build(exp.DataType.Type.UINT),
    pd.UInt32Dtype(): exp.DataType.build(exp.DataType.Type.UINT),
    pd.UInt64Dtype: exp.DataType.build(exp.DataType.Type.UBIGINT),
    pd.UInt64Dtype(): exp.DataType.build(exp.DataType.Type.UBIGINT),
    pd.Float32Dtype: exp.DataType.build(exp.DataType.Type.FLOAT),
    pd.Float32Dtype(): exp.DataType.build(exp.DataType.Type.FLOAT),
    pd.Float64Dtype: exp.DataType.build(exp.DataType.Type.DOUBLE),
    pd.Float64Dtype(): exp.DataType.build(exp.DataType.Type.DOUBLE),
    pd.StringDtype: exp.DataType.build(exp.DataType.Type.TEXT),  # type: ignore
    pd.StringDtype(): exp.DataType.build(exp.DataType.Type.TEXT),
    pd.BooleanDtype: exp.DataType.build(exp.DataType.Type.BOOLEAN),
    pd.BooleanDtype(): exp.DataType.build(exp.DataType.Type.BOOLEAN),
    pd.Timestamp: exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    pd.DatetimeTZDtype: exp.DataType.build(exp.DataType.Type.TIMESTAMPTZ),
    pd.CategoricalDtype: exp.DataType.build(exp.DataType.Type.USERDEFINED),
    pd.SparseDtype: exp.DataType.build(exp.DataType.Type.USERDEFINED),
    pd.PeriodDtype: exp.DataType.build(exp.DataType.Type.USERDEFINED),
    pd.IntervalDtype: exp.DataType.build(exp.DataType.Type.USERDEFINED),
    pd.Timedelta: exp.DataType.build(exp.DataType.Type.INTERVAL),

    # PySpark Types
    pyspark_types.ByteType: exp.DataType.build(exp.DataType.Type.TINYINT),
    pyspark_types.ShortType: exp.DataType.build(exp.DataType.Type.SMALLINT),
    pyspark_types.IntegerType: exp.DataType.build(exp.DataType.Type.INT),
    pyspark_types.LongType: exp.DataType.build(exp.DataType.Type.BIGINT),
    pyspark_types.FloatType: exp.DataType.build(exp.DataType.Type.FLOAT),
    pyspark_types.DoubleType: exp.DataType.build(exp.DataType.Type.DOUBLE),
    pyspark_types.DecimalType: exp.DataType.build(exp.DataType.Type.DECIMAL),
    pyspark_types.StringType: exp.DataType.build(exp.DataType.Type.TEXT),
    pyspark_types.BinaryType: exp.DataType.build(exp.DataType.Type.BINARY),
    pyspark_types.BooleanType: exp.DataType.build(exp.DataType.Type.BOOLEAN),
    pyspark_types.DateType: exp.DataType.build(exp.DataType.Type.DATE),
    pyspark_types.TimestampType: exp.DataType.build(exp.DataType.Type.TIMESTAMP),
    pyspark_types.TimestampNTZType: exp.DataType.build(exp.DataType.Type.TIMESTAMPNTZ),
    pyspark_types.DayTimeIntervalType: exp.DataType.build(exp.DataType.Type.INTERVAL),
    pyspark_types.ArrayType: exp.DataType.build(exp.DataType.Type.ARRAY),
    pyspark_types.MapType: exp.DataType.build(exp.DataType.Type.MAP),
    pyspark_types.StructType: exp.DataType.build(exp.DataType.Type.STRUCT),
    pyspark_types.Row: exp.DataType.build(exp.DataType.Type.STRUCT),
    pyspark_types.NullType: exp.DataType.build(exp.DataType.Type.NULL),
    pyspark_types.UserDefinedType: exp.DataType.build(exp.DataType.Type.USERDEFINED),
}
try:
    _TYPE_MAPPINGS[pd.StringDtype("pyarrow")] = exp.DataType.build(exp.DataType.Type.TEXT)
except Exception:
    pass

@lru_cache()
def get_pandas_type_mappings() -> t.Dict[t.Any, exp.DataType]:
    return _TYPE_MAPPINGS

def _arrow_type_to_sqlglot(pa_type: pa.DataType) -> exp.DataType:
    """
    Converts a PyArrow DataType to an equivalent SQLGlot DataType.
    """
    if pa.types.is_dictionary(pa_type):
        return _arrow_type_to_sqlglot(pa_type.value_type)

    if pa.types.is_boolean(pa_type):
        return exp.DataType.build(exp.DataType.Type.BOOLEAN)
    elif pa.types.is_int8(pa_type):
        return exp.DataType.build(exp.DataType.Type.TINYINT)
    elif pa.types.is_int16(pa_type):
        return exp.DataType.build(exp.DataType.Type.SMALLINT)
    elif pa.types.is_int32(pa_type):
        return exp.DataType.build(exp.DataType.Type.INT)
    elif pa.types.is_int64(pa_type):
        return exp.DataType.build(exp.DataType.Type.BIGINT)
    elif pa.types.is_uint8(pa_type):
        return exp.DataType.build(exp.DataType.Type.UTINYINT)
    elif pa.types.is_uint16(pa_type):
        return exp.DataType.build(exp.DataType.Type.USMALLINT)
    elif pa.types.is_uint32(pa_type):
        return exp.DataType.build(exp.DataType.Type.UINT)
    elif pa.types.is_uint64(pa_type):
        return exp.DataType.build(exp.DataType.Type.UBIGINT)
    elif pa.types.is_float16(pa_type) or pa.types.is_float32(pa_type):
        return exp.DataType.build(exp.DataType.Type.FLOAT)
    elif pa.types.is_float64(pa_type):
        return exp.DataType.build(exp.DataType.Type.DOUBLE)
    elif (
        pa.types.is_string(pa_type)
        or pa.types.is_large_string(pa_type)
        or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(pa_type))
    ):
        return exp.DataType.build(exp.DataType.Type.TEXT)
    elif (
        pa.types.is_binary(pa_type)
        or pa.types.is_large_binary(pa_type)
        or pa.types.is_fixed_size_binary(pa_type)
        or (hasattr(pa.types, "is_binary_view") and pa.types.is_binary_view(pa_type))
    ):
        return exp.DataType.build(exp.DataType.Type.BINARY)
    elif pa.types.is_date(pa_type):
        return exp.DataType.build(exp.DataType.Type.DATE)
    elif pa.types.is_time(pa_type):
        return exp.DataType.build(exp.DataType.Type.TIME)
    elif pa.types.is_timestamp(pa_type):
        return (
            exp.DataType.build(exp.DataType.Type.TIMESTAMPTZ)
            if getattr(pa_type, "tz", None)
            else exp.DataType.build(exp.DataType.Type.TIMESTAMP)
        )
    elif pa.types.is_duration(pa_type) or (
        hasattr(pa.types, "is_interval") and pa.types.is_interval(pa_type)
    ):
        return exp.DataType.build(exp.DataType.Type.INTERVAL)
    elif pa.types.is_decimal(pa_type):
        return exp.DataType.build(exp.DataType.Type.DECIMAL)
    elif (
        pa.types.is_list(pa_type)
        or pa.types.is_large_list(pa_type)
        or pa.types.is_fixed_size_list(pa_type)
        or (hasattr(pa.types, "is_list_view") and pa.types.is_list_view(pa_type))
        or (hasattr(pa.types, "is_large_list_view") and pa.types.is_large_list_view(pa_type))
    ):
        return exp.DataType.build(exp.DataType.Type.ARRAY)
    elif pa.types.is_map(pa_type):
        return exp.DataType.build(exp.DataType.Type.MAP)
    elif pa.types.is_struct(pa_type):
        return exp.DataType.build(exp.DataType.Type.STRUCT)
    elif pa.types.is_null(pa_type):
        return exp.DataType.build(exp.DataType.Type.NULL)

    return exp.DataType.build(exp.DataType.Type.USERDEFINED)

def _resolve_object_value_type(
    v: t.Any,
    type_mappings: t.Dict[t.Any, exp.DataType],
    default: exp.DataType,
) -> exp.DataType:
    if isinstance(v, datetime.datetime):
        return (
            exp.DataType.build(exp.DataType.Type.TIMESTAMPTZ)
            if v.tzinfo is not None
            else exp.DataType.build(exp.DataType.Type.TIMESTAMP)
        )
    if type(v) is int:
        if v > 18446744073709551615 or v < -9223372036854775808:
            return exp.DataType.build(exp.DataType.Type.DECIMAL)
        if v > 9223372036854775807:
            return exp.DataType.build(exp.DataType.Type.UBIGINT)
    v_type = type(v)
    direct = type_mappings.get(v_type)
    if direct is not None:
        return direct
    if isinstance(v, np.generic):
        mapped = type_mappings.get(v.dtype) or type_mappings.get(type(v.dtype))
        if mapped is not None:
            return mapped
    for base in v_type.__mro__[1:]:
        if base is object:
            break
        mapped = type_mappings.get(base)
        if mapped is not None:
            return mapped
    return default


def _infer_object_series_type(
    series: pd.Series,
    type_mappings: t.Dict[t.Any, exp.DataType],
    sample_size: int = 1000,
) -> exp.DataType:
    """
    Infers the SQLGlot DataType of an object-dtype Series using bounded strided
    sampling with immediate early exit on str/TEXT or incompatible type mixes
    (similar to DuckDB's pandas_analyze_sample).
    """
    text_type = exp.DataType.build(exp.DataType.Type.TEXT)
    arr = series.to_numpy(copy=False)
    n = len(arr)
    if n == 0:
        return text_type

    step = max(1, n // sample_size)
    numeric_types = exp.DataType.INTEGER_TYPES | exp.DataType.REAL_TYPES
    signed_int_rank = {
        exp.DataType.Type.TINYINT: 1,
        exp.DataType.Type.SMALLINT: 2,
        exp.DataType.Type.INT: 3,
        exp.DataType.Type.BIGINT: 4,
    }
    unsigned_int_rank = {
        exp.DataType.Type.UTINYINT: 1,
        exp.DataType.Type.USMALLINT: 2,
        exp.DataType.Type.UINT: 3,
        exp.DataType.Type.UBIGINT: 4,
    }
    timestamp_types = {exp.DataType.Type.TIMESTAMP, exp.DataType.Type.TIMESTAMPTZ}
    exp_type: t.Optional[exp.DataType] = None

    def _is_missing(v: t.Any) -> bool:
        if v is None or v is pd.NA or v is pd.NaT:
            return True
        if isinstance(v, (float, np.floating)) and v != v:
            return True
        if isinstance(v, (np.datetime64, np.timedelta64)) and pd.isna(v):
            return True
        return False

    def _accumulate(v: t.Any) -> bool:
        nonlocal exp_type
        if type(v) is str:
            exp_type = text_type
            return True

        mapped = _resolve_object_value_type(v, type_mappings, text_type)
        if mapped.this == exp.DataType.Type.TEXT:
            exp_type = text_type
            return True

        if exp_type is None:
            exp_type = mapped
        elif mapped.this != exp_type.this:
            if exp_type.this in numeric_types and mapped.this in numeric_types:
                if exp_type.this in signed_int_rank and mapped.this in signed_int_rank:
                    exp_type = mapped if signed_int_rank[mapped.this] > signed_int_rank[exp_type.this] else exp_type
                elif exp_type.this in unsigned_int_rank and mapped.this in unsigned_int_rank:
                    exp_type = mapped if unsigned_int_rank[mapped.this] > unsigned_int_rank[exp_type.this] else exp_type
                elif (
                    exp_type.this == exp.DataType.Type.DECIMAL and mapped.this in exp.DataType.INTEGER_TYPES
                ) or (
                    mapped.this == exp.DataType.Type.DECIMAL and exp_type.this in exp.DataType.INTEGER_TYPES
                ):
                    exp_type = exp.DataType.build(exp.DataType.Type.DECIMAL)
                else:
                    exp_type = exp.DataType.build(exp.DataType.Type.DOUBLE)
            elif exp_type.this in timestamp_types and mapped.this in timestamp_types:
                exp_type = exp.DataType.build(exp.DataType.Type.TIMESTAMPTZ)
            elif (exp_type.this == exp.DataType.Type.DATE and mapped.this in timestamp_types) or (
                mapped.this == exp.DataType.Type.DATE and exp_type.this in timestamp_types
            ):
                exp_type = mapped if mapped.this in timestamp_types else exp_type
            else:
                exp_type = text_type
                return True
        return False

    for v in arr[::step]:
        if _is_missing(v):
            continue
        if _accumulate(v):
            return text_type

    if exp_type is None and step > 1:
        seen = 0
        for v in arr:
            if _is_missing(v):
                continue
            if _accumulate(v):
                return text_type
            seen += 1
            if seen >= sample_size:
                break

    return exp_type if exp_type is not None else text_type

def columns_to_types_from_dtypes(
    dtypes: t.Iterable[t.Tuple[t.Hashable, t.Any]],
    df: t.Optional[pd.DataFrame] = None,
) -> t.Dict[str, exp.DataType]:
    result = OrderedDict()
    type_mappings = get_pandas_type_mappings()
    for column_name, column_type in dtypes:
        exp_type: t.Optional[exp.DataType] = None
        # Check DatetimeTZDtype explicitly
        if hasattr(pd, "DatetimeTZDtype") and isinstance(column_type, pd.DatetimeTZDtype):
            exp_type = exp.DataType.build(exp.DataType.Type.TIMESTAMPTZ)
        # Check ArrowDtype dynamically
        elif hasattr(pd, "ArrowDtype") and isinstance(column_type, pd.ArrowDtype):
            exp_type = _arrow_type_to_sqlglot(column_type.pyarrow_dtype)
        # Check Object dtype with sample inference if DataFrame is available
        elif (
            not isinstance(column_type, pd.api.extensions.ExtensionDtype)
            and (
                column_type == np.dtype("O")
                or column_type == object
                or getattr(column_type, "kind", None) == "O"
                or isinstance(column_type, getattr(np.dtypes, "ObjectDType", ()))
            )
        ):
            if df is not None and column_name in df.columns:
                exp_type = _infer_object_series_type(df[column_name], type_mappings)
            else:
                exp_type = exp.DataType.build(exp.DataType.Type.TEXT)
        else:
            exp_type = type_mappings.get(column_type) or type_mappings.get(type(column_type))

        if not exp_type:
            raise ValueError(f"Unsupported pandas type '{column_type}'")
        result[str(column_name)] = exp_type
    return result

def columns_to_types_from_df(df: DataFrameType) -> t.Dict[str, exp.DataType]:
    if isinstance(df, pd.DataFrame):
        return columns_to_types_from_dtypes(df.dtypes.items(), df=df)
    elif isinstance(df, pyspark.sql.DataFrame):
        result = OrderedDict()
        for column in df.schema:
            column_name = column.name
            column_type = type(column.dataType)
            exp_type: t.Optional[exp.DataType] = _TYPE_MAPPINGS.get(column_type)
            if not exp_type:
                for base in column_type.__mro__[1:]:
                    if base is object:
                        break
                    exp_type = _TYPE_MAPPINGS.get(base)
                    if exp_type:
                        break
            if not exp_type:
                raise ValueError(f"Unsupported pyspark type '{column_type}'")
            result[str(column_name)] = exp_type
    else:
        result = None

    return result

def to_pandas_dtype(data_type: exp.DataType | exp.DATA_TYPE) -> str:
    """
    Deterministically maps any SQLGlot DataType to a standard Pandas/NumPy dtype string.
    """
    dtype = exp.DataType.build(data_type) if not isinstance(data_type, exp.DataType) else data_type
    t: exp.DataType.Type = dtype.this

    if t in (exp.DataType.Type.BOOLEAN, exp.DataType.Type.BIT):
        return "bool"

    if t in exp.DataType.SIGNED_INTEGER_TYPES or t in (
        exp.DataType.Type.SERIAL,
        exp.DataType.Type.SMALLSERIAL,
        exp.DataType.Type.BIGSERIAL,
    ):
        int_width_map = {
            "tinyint": "int8",
            "smallint": "int16",
            "smallserial": "int16",
            "int": "int32",
            "mediumint": "int32",
            "serial": "int32",
        }
        return int_width_map.get(t.value.lower(), "int64")

    if t in exp.DataType.UNSIGNED_INTEGER_TYPES:
        uint_width_map = {
            "utinyint": "uint8",
            "usmallint": "uint16",
            "uint": "uint32",
            "umediumint": "uint32",
        }
        return uint_width_map.get(t.value.lower(), "uint64")

    if t in exp.DataType.REAL_TYPES:
        return "float32" if t == exp.DataType.Type.FLOAT else "float64"

    # Pure Time-of-day (TIME, TIMETZ, TIME_NS) has no native NumPy date type, so it remains 'object'
    if t in (exp.DataType.Type.TIME, exp.DataType.Type.TIMETZ, getattr(exp.DataType.Type, "TIME_NS", None)):
        return "object"

    if t in (exp.DataType.Type.TIMESTAMPTZ, exp.DataType.Type.TIMESTAMPLTZ):
        return "datetime64[ns, UTC]"

    if t in exp.DataType.TEMPORAL_TYPES:
        return "datetime64[ns]"

    if t == exp.DataType.Type.INTERVAL:
        return "timedelta64[ns]"

    # Fallback for Strings, Binary, JSON, Arrays, Structs, Maps, Objects, etc.
    return "object"

def promote_pandas_dtype(dt1: t.Any, dt2: t.Any) -> t.Any:
    """
    Returns the wider compatible Pandas/Arrow dtype when merging schema columns across files
    (e.g. int64 + double -> float64, int32 + int64 -> int64, int64 + string -> object).
    """
    if dt1 == dt2:
        return dt1
    has_arrow_dtype = hasattr(pd, "ArrowDtype")
    if has_arrow_dtype and isinstance(dt1, pd.ArrowDtype) and pa.types.is_dictionary(dt1.pyarrow_dtype):
        dt1 = pd.ArrowDtype(dt1.pyarrow_dtype.value_type)
    if has_arrow_dtype and isinstance(dt2, pd.ArrowDtype) and pa.types.is_dictionary(dt2.pyarrow_dtype):
        dt2 = pd.ArrowDtype(dt2.pyarrow_dtype.value_type)
    if dt1 == dt2:
        return dt1
    is_null1 = has_arrow_dtype and isinstance(dt1, pd.ArrowDtype) and pa.types.is_null(dt1.pyarrow_dtype)
    is_null2 = has_arrow_dtype and isinstance(dt2, pd.ArrowDtype) and pa.types.is_null(dt2.pyarrow_dtype)
    if is_null1:
        return dt2
    if is_null2:
        return dt1
    if dt1 == object or dt2 == object:
        return pd.Series(dtype="object").dtype

    def _is_ext(dt: t.Any) -> bool:
        if isinstance(dt, pd.SparseDtype):
            return isinstance(dt.subtype, pd.api.extensions.ExtensionDtype)
        return isinstance(dt, pd.api.extensions.ExtensionDtype)

    is_bool1 = not isinstance(dt1, pd.CategoricalDtype) and pd.api.types.is_bool_dtype(dt1)
    is_bool2 = not isinstance(dt2, pd.CategoricalDtype) and pd.api.types.is_bool_dtype(dt2)
    if is_bool1 and is_bool2:
        if _is_ext(dt1) != _is_ext(dt2):
            return dt1 if _is_ext(dt1) else dt2
        if isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype):
            return dt2 if isinstance(dt1, pd.SparseDtype) else dt1
        return dt1
    if is_bool1 != is_bool2:
        return pd.Series(dtype="object").dtype

    is_int1 = (
        pa.types.is_integer(dt1.pyarrow_dtype)
        if (has_arrow_dtype and isinstance(dt1, pd.ArrowDtype))
        else pd.api.types.is_integer_dtype(dt1)
    )
    is_int2 = (
        pa.types.is_integer(dt2.pyarrow_dtype)
        if (has_arrow_dtype and isinstance(dt2, pd.ArrowDtype))
        else pd.api.types.is_integer_dtype(dt2)
    )
    is_flt1 = (
        pa.types.is_floating(dt1.pyarrow_dtype)
        if (has_arrow_dtype and isinstance(dt1, pd.ArrowDtype))
        else pd.api.types.is_float_dtype(dt1)
    )
    is_flt2 = (
        pa.types.is_floating(dt2.pyarrow_dtype)
        if (has_arrow_dtype and isinstance(dt2, pd.ArrowDtype))
        else pd.api.types.is_float_dtype(dt2)
    )

    def _dtype_itemsize(dt: t.Any) -> int:
        if isinstance(dt, pd.SparseDtype):
            return dt.subtype.itemsize
        return getattr(dt, "itemsize", 8)

    is_dec1 = has_arrow_dtype and isinstance(dt1, pd.ArrowDtype) and pa.types.is_decimal(dt1.pyarrow_dtype)
    is_dec2 = has_arrow_dtype and isinstance(dt2, pd.ArrowDtype) and pa.types.is_decimal(dt2.pyarrow_dtype)
    if (is_dec1 and is_flt2) or (is_dec2 and is_flt1):
        return pd.Series(dtype="float64").dtype
    if (is_dec1 and is_int2) or (is_dec2 and is_int1):
        dec_dt = dt1.pyarrow_dtype if is_dec1 else dt2.pyarrow_dtype
        int_dt = dt2 if is_dec1 else dt1
        sz = _dtype_itemsize(int_dt)
        int_digits = {1: 3, 2: 5, 4: 10, 8: 20}.get(sz, 20)
        req_prec = max(dec_dt.precision, int_digits + dec_dt.scale)
        if pa.types.is_decimal256(dec_dt) or req_prec > 38:
            return pd.ArrowDtype(pa.decimal256(min(76, req_prec), dec_dt.scale))
        return pd.ArrowDtype(pa.decimal128(req_prec, dec_dt.scale))

    if (is_int1 and is_flt2) or (is_flt1 and is_int2):
        return pd.Series(dtype="float64").dtype
    if is_flt1 and is_flt2:
        sz1 = _dtype_itemsize(dt1)
        sz2 = _dtype_itemsize(dt2)
        if sz1 > sz2:
            wider = dt1
        elif sz2 > sz1:
            wider = dt2
        elif _is_ext(dt1) != _is_ext(dt2):
            wider = dt1 if _is_ext(dt1) else dt2
        elif isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype):
            wider = dt2 if isinstance(dt1, pd.SparseDtype) else dt1
        else:
            wider = dt1
        if isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype) and isinstance(wider, pd.SparseDtype):
            wider = wider.subtype
        if _is_ext(dt1) or _is_ext(dt2):
            if _is_ext(wider):
                return wider
            return pd.Float32Dtype() if max(sz1, sz2) <= 4 else pd.Float64Dtype()
        return wider
    if is_int1 and is_int2:
        sz1 = _dtype_itemsize(dt1)
        sz2 = _dtype_itemsize(dt2)
        k1 = getattr(dt1, "kind", "i")
        k2 = getattr(dt2, "kind", "i")
        if k1 == k2:
            if sz1 > sz2:
                wider = dt1
            elif sz2 > sz1:
                wider = dt2
            elif _is_ext(dt1) != _is_ext(dt2):
                wider = dt1 if _is_ext(dt1) else dt2
            elif isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype):
                wider = dt2 if isinstance(dt1, pd.SparseDtype) else dt1
            else:
                wider = dt1
            if isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype) and isinstance(wider, pd.SparseDtype):
                wider = wider.subtype
            if _is_ext(dt1) or _is_ext(dt2):
                if _is_ext(wider):
                    return wider
                max_sz = max(sz1, sz2)
                nullable_int_map = {
                    ("i", 1): pd.Int8Dtype(),
                    ("i", 2): pd.Int16Dtype(),
                    ("i", 4): pd.Int32Dtype(),
                    ("i", 8): pd.Int64Dtype(),
                    ("u", 1): pd.UInt8Dtype(),
                    ("u", 2): pd.UInt16Dtype(),
                    ("u", 4): pd.UInt32Dtype(),
                    ("u", 8): pd.UInt64Dtype(),
                }
                return nullable_int_map.get((k1, max_sz), wider)
            return wider
        return pd.Series(dtype="float64").dtype

    is_date1 = has_arrow_dtype and isinstance(dt1, pd.ArrowDtype) and pa.types.is_date(dt1.pyarrow_dtype)
    is_date2 = has_arrow_dtype and isinstance(dt2, pd.ArrowDtype) and pa.types.is_date(dt2.pyarrow_dtype)
    is_dt1 = pd.api.types.is_datetime64_any_dtype(dt1) and not is_date1
    is_dt2 = pd.api.types.is_datetime64_any_dtype(dt2) and not is_date2
    if (is_dt1 or is_date1) and (is_dt2 or is_date2):
        if is_date1 and is_date2:
            return pd.ArrowDtype(pa.date64())

        def _dt_tz(dt: t.Any) -> t.Any:
            if isinstance(dt, pd.DatetimeTZDtype):
                return dt.tz
            if has_arrow_dtype and isinstance(dt, pd.ArrowDtype) and pa.types.is_timestamp(dt.pyarrow_dtype):
                return dt.pyarrow_dtype.tz
            return None

        def _dt_unit(dt: t.Any) -> t.Optional[str]:
            if isinstance(dt, pd.DatetimeTZDtype):
                return dt.unit
            if has_arrow_dtype and isinstance(dt, pd.ArrowDtype) and pa.types.is_timestamp(dt.pyarrow_dtype):
                return dt.pyarrow_dtype.unit
            if isinstance(dt, pd.SparseDtype) and dt.subtype.kind == "M":
                return np.datetime_data(dt.subtype)[0]
            if isinstance(dt, np.dtype) and dt.kind == "M":
                return np.datetime_data(dt)[0]
            return None

        def _dt_unit_rank(dt: t.Any) -> int:
            unit_ranks = {
                "Y": 0, "M": 1, "W": 2, "D": 3,
                "h": 4, "m": 5, "s": 6, "ms": 7, "us": 8, "ns": 9,
                "ps": 10, "fs": 11, "as": 12,
            }
            unit = _dt_unit(dt)
            return unit_ranks.get(unit, 0) if unit is not None else -1

        tz1 = _dt_tz(dt1)
        tz2 = _dt_tz(dt2)
        if tz1 is not None or tz2 is not None:
            if tz1 is not None and tz2 is not None:
                wider = dt1 if _dt_unit_rank(dt1) >= _dt_unit_rank(dt2) else dt2
                if str(tz1) == str(tz2):
                    return wider
                unit = _dt_unit(wider)
                return pd.DatetimeTZDtype(unit if unit in ("s", "ms", "us", "ns") else "ns", "UTC")
            return pd.Series(dtype="datetime64[ns, UTC]").dtype
        if is_dt1 and is_dt2:
            r1, r2 = _dt_unit_rank(dt1), _dt_unit_rank(dt2)
            if r1 != r2:
                wider = dt1 if r1 > r2 else dt2
            elif isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype):
                wider = dt2 if isinstance(dt1, pd.SparseDtype) else dt1
            else:
                wider = dt1
            if isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype) and isinstance(wider, pd.SparseDtype):
                wider = wider.subtype
            return wider
        res = dt1 if is_dt1 else dt2
        if isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype) and isinstance(res, pd.SparseDtype):
            res = res.subtype
        return res

    is_td1 = (
        pa.types.is_duration(dt1.pyarrow_dtype)
        if (has_arrow_dtype and isinstance(dt1, pd.ArrowDtype))
        else pd.api.types.is_timedelta64_dtype(dt1)
    )
    is_td2 = (
        pa.types.is_duration(dt2.pyarrow_dtype)
        if (has_arrow_dtype and isinstance(dt2, pd.ArrowDtype))
        else pd.api.types.is_timedelta64_dtype(dt2)
    )
    if is_td1 and is_td2:
        def _td_unit_rank(dt: t.Any) -> int:
            unit_ranks = {
                "Y": 0, "M": 1, "W": 2, "D": 3,
                "h": 4, "m": 5, "s": 6, "ms": 7, "us": 8, "ns": 9,
                "ps": 10, "fs": 11, "as": 12,
            }
            if has_arrow_dtype and isinstance(dt, pd.ArrowDtype) and pa.types.is_duration(dt.pyarrow_dtype):
                return unit_ranks.get(dt.pyarrow_dtype.unit, 0)
            if isinstance(dt, pd.SparseDtype) and dt.subtype.kind == "m":
                return unit_ranks.get(np.datetime_data(dt.subtype)[0], 0)
            if isinstance(dt, np.dtype) and dt.kind == "m":
                return unit_ranks.get(np.datetime_data(dt)[0], 0)
            return -1

        r1, r2 = _td_unit_rank(dt1), _td_unit_rank(dt2)
        if r1 != r2:
            wider = dt1 if r1 > r2 else dt2
        elif isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype):
            wider = dt2 if isinstance(dt1, pd.SparseDtype) else dt1
        else:
            wider = dt1
        if isinstance(dt1, pd.SparseDtype) != isinstance(dt2, pd.SparseDtype) and isinstance(wider, pd.SparseDtype):
            wider = wider.subtype
        return wider

    if (
        hasattr(pd, "ArrowDtype")
        and isinstance(dt1, pd.ArrowDtype)
        and isinstance(dt2, pd.ArrowDtype)
    ):
        pa1, pa2 = dt1.pyarrow_dtype, dt2.pyarrow_dtype
        if pa.types.is_decimal(pa1) and pa.types.is_decimal(pa2):
            max_scale = max(pa1.scale, pa2.scale)
            max_int_digits = max(pa1.precision - pa1.scale, pa2.precision - pa2.scale)
            total_prec = max_int_digits + max_scale
            if pa.types.is_decimal256(pa1) or pa.types.is_decimal256(pa2) or total_prec > 38:
                return pd.ArrowDtype(pa.decimal256(min(76, total_prec), max_scale))
            return pd.ArrowDtype(pa.decimal128(min(38, total_prec), max_scale))

        is_list_view = getattr(pa.types, "is_list_view", lambda _: False)
        is_large_list_view = getattr(pa.types, "is_large_list_view", lambda _: False)
        is_list1 = (
            pa.types.is_list(pa1)
            or pa.types.is_large_list(pa1)
            or pa.types.is_fixed_size_list(pa1)
            or is_list_view(pa1)
            or is_large_list_view(pa1)
        )
        is_list2 = (
            pa.types.is_list(pa2)
            or pa.types.is_large_list(pa2)
            or pa.types.is_fixed_size_list(pa2)
            or is_list_view(pa2)
            or is_large_list_view(pa2)
        )
        if is_list1 and is_list2:
            try:
                unified = pa.unify_schemas(
                    [pa.schema([pa.field("x", pa1)]), pa.schema([pa.field("x", pa2)])],
                    promote_options="permissive",
                ).field(0).type
                return pd.ArrowDtype(unified)
            except Exception:
                return pd.ArrowDtype(pa.list_(pa.string()))

        if pa.types.is_struct(pa1) and pa.types.is_struct(pa2):
            try:
                unified = pa.unify_schemas(
                    [pa.schema([pa.field("x", pa1)]), pa.schema([pa.field("x", pa2)])],
                    promote_options="permissive",
                ).field(0).type
                return pd.ArrowDtype(unified)
            except Exception:
                return pd.Series(dtype="object").dtype

        if pa.types.is_map(pa1) and pa.types.is_map(pa2):
            try:
                unified = pa.unify_schemas(
                    [pa.schema([pa.field("x", pa1)]), pa.schema([pa.field("x", pa2)])],
                    promote_options="permissive",
                ).field(0).type
                return pd.ArrowDtype(unified)
            except Exception:
                return pd.Series(dtype="object").dtype

        if pa.types.is_date(pa1) and pa.types.is_date(pa2):
            return pd.ArrowDtype(pa.date64())

        if pa.types.is_time(pa1) and pa.types.is_time(pa2):
            time_unit_ranks = {"s": 1, "ms": 2, "us": 3, "ns": 4}
            unit = pa1.unit if time_unit_ranks.get(pa1.unit, 0) >= time_unit_ranks.get(pa2.unit, 0) else pa2.unit
            if unit in ("us", "ns"):
                return pd.ArrowDtype(pa.time64(unit))
            return pd.ArrowDtype(pa.time32(unit))

        is_bin_view = getattr(pa.types, "is_binary_view", lambda _: False)
        is_bin1 = (
            pa.types.is_binary(pa1)
            or pa.types.is_large_binary(pa1)
            or pa.types.is_fixed_size_binary(pa1)
            or is_bin_view(pa1)
        )
        is_bin2 = (
            pa.types.is_binary(pa2)
            or pa.types.is_large_binary(pa2)
            or pa.types.is_fixed_size_binary(pa2)
            or is_bin_view(pa2)
        )
        if is_bin1 and is_bin2:
            if pa.types.is_large_binary(pa1) or pa.types.is_large_binary(pa2):
                return pd.ArrowDtype(pa.large_binary())
            return pd.ArrowDtype(pa.binary())

    def _is_np_bytes(dt: t.Any) -> bool:
        base = dt.subtype if isinstance(dt, pd.SparseDtype) else dt
        return isinstance(base, np.dtype) and base.kind == "S"

    is_np_bytes1 = _is_np_bytes(dt1)
    is_np_bytes2 = _is_np_bytes(dt2)
    if is_np_bytes1 or is_np_bytes2:
        if is_np_bytes1 and is_np_bytes2:
            return pd.ArrowDtype(pa.binary()) if has_arrow_dtype else pd.Series(dtype="object").dtype
        other = dt2 if is_np_bytes1 else dt1
        is_bin_view = getattr(pa.types, "is_binary_view", lambda _: False)
        if (
            has_arrow_dtype
            and isinstance(other, pd.ArrowDtype)
            and (
                pa.types.is_binary(other.pyarrow_dtype)
                or pa.types.is_large_binary(other.pyarrow_dtype)
                or pa.types.is_fixed_size_binary(other.pyarrow_dtype)
                or is_bin_view(other.pyarrow_dtype)
            )
        ):
            if pa.types.is_large_binary(other.pyarrow_dtype):
                return pd.ArrowDtype(pa.large_binary())
            return pd.ArrowDtype(pa.binary())
        return pd.Series(dtype="object").dtype

    is_str_view = getattr(pa.types, "is_string_view", lambda _: False)
    is_str1 = (
        (
            pa.types.is_string(dt1.pyarrow_dtype)
            or pa.types.is_large_string(dt1.pyarrow_dtype)
            or is_str_view(dt1.pyarrow_dtype)
        )
        if (has_arrow_dtype and isinstance(dt1, pd.ArrowDtype))
        else pd.api.types.is_string_dtype(dt1)
    )
    is_str2 = (
        (
            pa.types.is_string(dt2.pyarrow_dtype)
            or pa.types.is_large_string(dt2.pyarrow_dtype)
            or is_str_view(dt2.pyarrow_dtype)
        )
        if (has_arrow_dtype and isinstance(dt2, pd.ArrowDtype))
        else pd.api.types.is_string_dtype(dt2)
    )
    if is_str1 and is_str2:
        if (
            has_arrow_dtype
            and isinstance(dt1, pd.ArrowDtype)
            and isinstance(dt2, pd.ArrowDtype)
            and (pa.types.is_large_string(dt1.pyarrow_dtype) or pa.types.is_large_string(dt2.pyarrow_dtype))
        ):
            return pd.ArrowDtype(pa.large_string())
        return pd.StringDtype()

    return pd.Series(dtype="object").dtype

@lru_cache(maxsize=1)
def _get_merge_scalar_dtypes() -> t.Dict[str, t.Any]:
    return {
        "bool": np.dtype("bool"),
        "int64": np.dtype("int64"),
        "uint64": np.dtype("uint64"),
        "float64": np.dtype("float64"),
        "string": pd.StringDtype(),
        "binary": pd.ArrowDtype(pa.binary()),
        "ts_utc": pd.DatetimeTZDtype("ns", "UTC"),
        "ts_naive": np.dtype("datetime64[ns]"),
        "date32": pd.ArrowDtype(pa.date32()),
        "time64": pd.ArrowDtype(pa.time64("us")),
        "decimal": pd.ArrowDtype(pa.decimal128(38, 10)),
        "timedelta": np.dtype("timedelta64[ns]"),
        "list_str": pd.ArrowDtype(pa.list_(pa.string())),
        "map_str": pd.ArrowDtype(pa.map_(pa.string(), pa.string())),
    }


def merge_schema_dfs(dfs: t.Sequence[pd.DataFrame]) -> pd.DataFrame:
    """
    Merges small schema-inference DataFrames (typically 0 or 1 row each) without
    pd.concat() upcasting disjoint integers to float64 or mixing Python types in
    object columns.
    """
    non_empty_col_dfs = [df for df in dfs if df is not None and len(df.columns) > 0]
    if not non_empty_col_dfs:
        return pd.DataFrame()
    if len(non_empty_col_dfs) == 1:
        return non_empty_col_dfs[0]

    scalar_dtypes = _get_merge_scalar_dtypes()
    dt_bool = scalar_dtypes["bool"]
    dt_int64 = scalar_dtypes["int64"]
    dt_uint64 = scalar_dtypes["uint64"]
    dt_float64 = scalar_dtypes["float64"]
    dt_string = scalar_dtypes["string"]
    dt_binary = scalar_dtypes["binary"]
    dt_ts_utc = scalar_dtypes["ts_utc"]
    dt_ts_naive = scalar_dtypes["ts_naive"]
    dt_date32 = scalar_dtypes["date32"]
    dt_time64 = scalar_dtypes["time64"]
    dt_decimal = scalar_dtypes["decimal"]
    dt_timedelta = scalar_dtypes["timedelta"]
    dt_list_str = scalar_dtypes["list_str"]
    dt_map_str = scalar_dtypes["map_str"]

    def _is_missing(v: t.Any) -> bool:
        if v is None or v is pd.NA or v is pd.NaT:
            return True
        if isinstance(v, (float, np.floating)) and v != v:
            return True
        if isinstance(v, (np.datetime64, np.timedelta64)) and pd.isna(v):
            return True
        return False

    def _scalar_to_pandas_dtype(sample: t.Any) -> t.Any:
        if isinstance(sample, (bool, np.bool_)):
            return dt_bool
        if isinstance(sample, np.timedelta64):
            return dt_timedelta
        if isinstance(sample, np.datetime64):
            return dt_date32 if np.datetime_data(sample.dtype)[0] == "D" else dt_ts_naive
        if isinstance(sample, np.unsignedinteger):
            return sample.dtype
        if isinstance(sample, int):
            if sample > 18446744073709551615 or sample < -9223372036854775808:
                return dt_decimal
            if sample > 9223372036854775807:
                return dt_uint64
            return dt_int64
        if isinstance(sample, np.integer):
            return dt_int64
        if isinstance(sample, (float, np.floating)):
            return dt_float64
        if isinstance(sample, str):
            return dt_string
        if isinstance(sample, (bytes, bytearray)):
            return dt_binary
        if isinstance(sample, datetime.datetime):
            return dt_ts_utc if sample.tzinfo else dt_ts_naive
        if isinstance(sample, datetime.date):
            return dt_date32
        if isinstance(sample, datetime.time):
            return dt_time64
        if isinstance(sample, decimal.Decimal):
            return dt_decimal
        if isinstance(sample, datetime.timedelta):
            return dt_timedelta
        if isinstance(sample, (list, np.ndarray)):
            return dt_list_str
        if isinstance(sample, dict):
            return dt_map_str
        return dt_string

    def _effective_col_dtype(df: pd.DataFrame, col: t.Any, sample_size: int = 1000) -> t.Optional[t.Any]:
        dt = df[col].dtype
        if dt != object:
            return dt
        arr = df[col].to_numpy(copy=False)
        n = len(arr)
        if n == 0:
            return None

        step = max(1, n // sample_size)
        inferred: t.Optional[t.Any] = None

        def _accumulate(sample: t.Any) -> bool:
            nonlocal inferred
            sample_dt = _scalar_to_pandas_dtype(sample)
            if inferred is None:
                inferred = sample_dt
            elif inferred != sample_dt:
                promoted = promote_pandas_dtype(inferred, sample_dt)
                inferred = dt_string if promoted == object else promoted
            return inferred is dt_string or isinstance(inferred, pd.StringDtype)

        for sample in arr[::step]:
            if _is_missing(sample):
                continue
            if _accumulate(sample):
                return inferred

        if inferred is None and step > 1:
            seen = 0
            for sample in arr:
                if _is_missing(sample):
                    continue
                if _accumulate(sample):
                    return inferred
                seen += 1
                if seen >= sample_size:
                    break

        return inferred

    col_dtypes: t.Dict[t.Any, t.Optional[t.Any]] = {}
    for df in non_empty_col_dfs:
        for col in df.columns:
            eff_dt = _effective_col_dtype(df, col)
            if col not in col_dtypes:
                col_dtypes[col] = eff_dt
            elif eff_dt is not None:
                if col_dtypes[col] is None:
                    col_dtypes[col] = eff_dt
                else:
                    promoted = promote_pandas_dtype(col_dtypes[col], eff_dt)
                    col_dtypes[col] = pd.StringDtype() if promoted == object else promoted

    return pd.DataFrame({
        col: pd.Series(dtype=(dt if dt is not None else "object"))
        for col, dt in col_dtypes.items()
    })

def empty_pandas_df(schema: t.Dict[str, exp.DataType | exp.DATA_TYPE]) -> pd.DataFrame:
    return pd.DataFrame({
        col: pd.Series(dtype=to_pandas_dtype(dtype))
        for col, dtype in schema.items()
    })

def needs_conversion(old_dtype: exp.DATA_TYPE, new_dtype: exp.DATA_TYPE):
    old_dtype = exp.DataType.build(old_dtype)
    new_dtype = exp.DataType.build(new_dtype)
    if old_dtype.this in exp.DataType.NUMERIC_TYPES and new_dtype.this in exp.DataType.NUMERIC_TYPES:
        return False
    if old_dtype.this in exp.DataType.TEXT_TYPES and new_dtype.this in exp.DataType.TEXT_TYPES:
        return False
    if old_dtype.this in {exp.DataType.Type.BINARY, exp.DataType.Type.VARBINARY} and new_dtype.this in {exp.DataType.Type.BINARY, exp.DataType.Type.VARBINARY}:
        return False
    if old_dtype.this in exp.DataType.ARRAY_TYPES and new_dtype.this in exp.DataType.ARRAY_TYPES:
        return False
    if old_dtype.this in {exp.DataType.Type.USERDEFINED, exp.DataType.Type.UNKNOWN} or new_dtype.this in {exp.DataType.Type.USERDEFINED, exp.DataType.Type.UNKNOWN}:
        return True
    return not old_dtype.is_type(new_dtype)

def cast_pandas(df: pd.DataFrame, column_name: str, dtype: str) -> pd.Series:
    base_dtype = extract_name_wo_params(dtype).strip().lower()
    mapping = {
        "tinyint": "int8",
        "smallint": "int16",
        "int": "int",
        "integer": "int",
        "bigint": "int64",
        "long": "int64",
        "utinyint": "uint8",
        "usmallint": "uint16",
        "uint": "uint32",
        "ubigint": "uint64",
        "float": "float",
        "double": "double",
        "decimal": "double",
        "numeric": "double",
        "bool": "bool",
        "boolean": "bool",
        "string": "string",
        "varchar": "string",
        "char": "string",
        "text": "string",
        "nvarchar": "string",
        "nchar": "string",
        "binary": "bytes",
        "varbinary": "bytes",
        "date": "datetime64[D]",
        "timestamp": "datetime64[ns]",
        "timestamp_ntz": "datetime64[ns]",
        "timestamp without time zone": "datetime64[ns]",
        "timestamptz": "datetime64[ns, UTC]",
        "timestamp_ltz": "datetime64[ns, UTC]",
        "timestamp with time zone": "datetime64[ns, UTC]",
        "datetime": "datetime64[ns]",
        "interval": "timedelta64[ns]",
    }
    series = df[column_name]
    if base_dtype == "array":
        return series.map(list, na_action="ignore")
    if base_dtype in ("map", "struct"):
        return series.map(
            lambda x: x.asDict(recursive=True) if hasattr(x, "asDict") else dict(x),
            na_action="ignore",
        )
    if isinstance(series.dtype, pd.CategoricalDtype) and isinstance(
        series.dtype.categories.dtype, pd.api.extensions.ExtensionDtype
    ):
        series = series.astype(series.dtype.categories.dtype)

    mapped_dtype = mapping.get(base_dtype, dtype)
    if mapped_dtype == "bool":
        def _is_arrow_string_dtype(dt: t.Any) -> bool:
            if not (hasattr(pd, "ArrowDtype") and isinstance(dt, pd.ArrowDtype)):
                return False
            pa_dt = dt.pyarrow_dtype
            if pa.types.is_dictionary(pa_dt):
                pa_dt = pa_dt.value_type
            return (
                pa.types.is_string(pa_dt)
                or pa.types.is_large_string(pa_dt)
                or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(pa_dt))
            )

        def _is_arrow_numeric_dtype(dt: t.Any) -> bool:
            if not (hasattr(pd, "ArrowDtype") and isinstance(dt, pd.ArrowDtype)):
                return False
            pa_dt = dt.pyarrow_dtype
            if pa.types.is_dictionary(pa_dt):
                pa_dt = pa_dt.value_type
            return (
                pa.types.is_integer(pa_dt)
                or pa.types.is_floating(pa_dt)
                or pa.types.is_decimal(pa_dt)
            )

        has_na = series.isna().any()
        is_sparse_str = isinstance(series.dtype, pd.SparseDtype) and (
            series.dtype.subtype == object or pd.api.types.is_string_dtype(series.dtype.subtype)
        )
        is_cat_num = (
            isinstance(series.dtype, pd.CategoricalDtype)
            and pd.api.types.is_numeric_dtype(series.dtype.categories.dtype)
        )
        is_cat_str = isinstance(series.dtype, pd.CategoricalDtype) and (
            series.dtype.categories.dtype == object
            or pd.api.types.is_string_dtype(series.dtype.categories.dtype)
            or _is_arrow_string_dtype(series.dtype.categories.dtype)
        )
        if (
            series.dtype == object
            or pd.api.types.is_string_dtype(series.dtype)
            or _is_arrow_string_dtype(series.dtype)
            or is_cat_str
            or is_sparse_str
        ):
            def _parse_bool(x: t.Any) -> t.Any:
                if isinstance(x, str):
                    low = x.strip().lower()
                    if low in ("true", "t", "1", "yes", "y"):
                        return True
                    if low in ("false", "f", "0", "no", "n"):
                        return False
                    raise ValueError(f"Cannot convert string {x!r} to boolean")
                return bool(x)

            if _is_arrow_string_dtype(series.dtype):
                source = pd.Series(
                    series.array._pa_array.to_pylist(),
                    index=series.index,
                    name=series.name,
                    dtype=object,
                )
            elif is_cat_str or is_sparse_str:
                source = series.astype(object)
            else:
                source = series
            parsed = source.map(_parse_bool, na_action="ignore")
            return parsed.astype("boolean" if has_na else "bool")
        if has_na and (
            (
                not (hasattr(pd, "ArrowDtype") and isinstance(series.dtype, pd.ArrowDtype))
                and pd.api.types.is_numeric_dtype(series.dtype)
            )
            or is_cat_num
            or _is_arrow_numeric_dtype(series.dtype)
        ):
            return series.ne(0).astype("boolean").mask(series.isna())
        return series.astype("boolean" if has_na else "bool")
    if mapped_dtype == "datetime64[D]":
        try:
            dt_series = pd.to_datetime(series)
        except ValueError:
            dt_series = pd.to_datetime(series, utc=True)
        if dt_series.dtype == object:
            dt_series = pd.to_datetime(series, utc=True)
        return dt_series.dt.normalize()
    if mapped_dtype == "datetime64[ns]":
        if series.dtype == np.dtype("datetime64[ns]"):
            return series
        if isinstance(series.dtype, pd.DatetimeTZDtype) or (
            hasattr(pd, "ArrowDtype")
            and isinstance(series.dtype, pd.ArrowDtype)
            and pa.types.is_timestamp(series.dtype.pyarrow_dtype)
            and series.dtype.pyarrow_dtype.tz is not None
        ):
            return series.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
        if isinstance(series.dtype, np.dtype) and series.dtype.kind == "M":
            return series.astype("datetime64[ns]")
        try:
            dt_series = pd.to_datetime(series)
        except ValueError:
            dt_series = pd.to_datetime(series, utc=True)
        if isinstance(dt_series.dtype, pd.DatetimeTZDtype):
            return dt_series.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
        if dt_series.dtype == object:
            dt_series = pd.to_datetime(series, utc=True)
            return dt_series.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
        return dt_series.astype("datetime64[ns]")
    if mapped_dtype == "datetime64[ns, UTC]":
        return pd.to_datetime(series, utc=True)
    if mapped_dtype == "bytes":
        return series.map(
            lambda x: x if isinstance(x, bytes) else (bytes(x) if isinstance(x, (bytearray, memoryview)) else str(x).encode()),
            na_action="ignore",
        )
    if mapped_dtype == "timedelta64[ns]":
        if isinstance(series.dtype, pd.SparseDtype):
            series = series.sparse.to_dense()
        is_int_series = (
            pa.types.is_integer(series.dtype.pyarrow_dtype)
            if (hasattr(pd, "ArrowDtype") and isinstance(series.dtype, pd.ArrowDtype))
            else pd.api.types.is_integer_dtype(series.dtype)
        )
        if is_int_series and series.isna().any():
            return pd.to_timedelta(series.fillna(0).astype("int64")).mask(series.isna())
        return pd.to_timedelta(series).astype("timedelta64[ns]")
    if series.isna().any():
        if series.dtype == object and mapped_dtype in ("float", "float32", "float64", "double"):
            series = series.where(~series.isna(), np.nan)
        nullable_mapping = {
            "int8": "Int8",
            "int16": "Int16",
            "int32": "Int32",
            "int": "Int64",
            "int64": "Int64",
            "uint8": "UInt8",
            "uint16": "UInt16",
            "uint32": "UInt32",
            "uint64": "UInt64",
            "bool": "boolean",
        }
        mapped_dtype = nullable_mapping.get(mapped_dtype, mapped_dtype)
    if mapped_dtype in ("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"):
        is_flt_series = (
            pa.types.is_floating(series.dtype.pyarrow_dtype)
            if (hasattr(pd, "ArrowDtype") and isinstance(series.dtype, pd.ArrowDtype))
            else pd.api.types.is_float_dtype(series.dtype)
        )
        if is_flt_series:
            series = np.trunc(series)
        elif isinstance(series.dtype, pd.CategoricalDtype) and pd.api.types.is_float_dtype(
            series.dtype.categories.dtype
        ):
            series = np.trunc(series.astype("float64"))
        else:
            try:
                return series.astype(mapped_dtype)
            except TypeError:
                truncated = [
                    int(x)
                    if (
                        (isinstance(x, decimal.Decimal) and x.is_finite())
                        or (isinstance(x, (float, np.floating)) and np.isfinite(x))
                    )
                    else x
                    for x in series
                ]
                series = pd.Series(truncated, index=series.index, name=series.name, dtype=object)
    return series.astype(mapped_dtype)

def get_spark_data_type(data_type: str, data_type_params: t.Optional[t.List[t.Any]] = None):
    from pyspark.sql.types import _parse_datatype_string

    if data_type_params is None:
        data_type_params = []

    ddl = data_type.strip()
    if data_type_params:
        data_type_lower = ddl.lower()
        if data_type_lower.startswith("array") or data_type_lower.startswith("map") or data_type_lower.startswith("struct"):
            ddl = ddl + f"""<{','.join(str(p) for p in data_type_params)}>"""
        else:
            ddl = ddl + f"""({','.join(str(p) for p in data_type_params)})"""

    return _parse_datatype_string(ddl)

def case_insensitive_column_name_mapping(df: DataFrameType) -> t.Dict[str, str]:
    col_map = SQLIdentifierDict()
    columns = get_columns_name(df)

    for c in columns:
        col_map[c] = c

    return col_map