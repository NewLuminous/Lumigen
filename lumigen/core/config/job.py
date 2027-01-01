from __future__ import annotations
import typing as t
import logging
from pydantic import BaseModel, Field, model_validator, field_validator, ValidationError, constr
from enum import Enum
from sqlglot import exp
from sqlmesh.core.config.base import BaseConfig

from utils.sql import dialect_insensitive_tbl_name, extract_main_table
from utils.errors import ConfigError

logger = logging.getLogger(__name__)
StringOrInt = t.Union[str, int]
CliOptionValue = t.Union[StringOrInt, t.List[StringOrInt]]


def coerce_env_dict(v: t.Any) -> t.Any:
    """Normalizes None to {} and coerces YAML scalar values (bool/int/float) to strings."""
    if v is None:
        return {}
    if not isinstance(v, dict):
        return v
    result: t.Dict[t.Any, t.Any] = {}
    for key, val in v.items():
        if isinstance(val, bool):
            result[key] = "true" if val else "false"
        elif isinstance(val, (int, float)):
            result[key] = str(val)
        else:
            result[key] = val
    return result


class JobMode(str, Enum):
    BATCH = "BATCH"
    STREAMING = "STREAMING"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def from_string(cls, value: t.Any) -> "JobMode":
        """Gets JobMode from string, case-insensitively. BATCH by default."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            return cls.BATCH

        _member_map_lower = {m.value.lower(): m for m in cls}
        _member_map_lower["stream"] = cls.STREAMING

        return _member_map_lower.get(value.strip().lower(), cls.BATCH)


class DataLoadMode(str, Enum):
    """Specifies the data loading strategy from the source.

    Options include:
    * `FULL`: Processes the entire dataset from the source in every run.
    * `INCREMENTAL`: Processes only new or changed data since the last run.
    """
    FULL = "FULL"
    INCREMENTAL = "INCREMENTAL"

    def __str__(self) -> str:
        return self.value


class DataSaveMode(str, Enum):
    """Supported processing schemes for saving data.

    Options include:
    * `APPEND`: Append contents to existing data.
    * `OVERWRITE`: Overwrite existing data.
    * `MERGE`: Merge contents with existing data.
    * `ERROR_IF_EXISTS`: Throw an exception if data already exists.
    * `IGNORE`: Silently ignore this operation if data already exists.
    """
    APPEND = "APPEND"
    OVERWRITE = "OVERWRITE"
    MERGE = "MERGE"
    ERROR_IF_EXISTS = "ERROR_IF_EXISTS"
    IGNORE = "IGNORE"

    def __str__(self) -> str:
        return self.value


_ENUM_FIELD_MAP: t.Dict[str, t.Type[Enum]] = {
    "data_save_mode": DataSaveMode,
    "data_load_mode": DataLoadMode,
    "job_mode": JobMode,
}


def normalize_topic_list_to_str_validator(v: t.Any) -> t.Any:
    if isinstance(v, list):
        topics = [str(item).strip() for item in v if item is not None and str(item).strip()]
        if not topics:
            raise ValueError("`source_topic`/`sink_topic` list cannot be empty.")
        return ",".join(topics)
    return v


class JobSourceRelatedFields(BaseModel):
    source_path: t.Optional[str] = None
    """The identifier for the data source (can be a table, collection, topic, etc.)."""
    source_query: t.Optional[str] = None
    """The query to extract data from the data source."""
    data_load_mode: DataLoadMode = DataLoadMode.FULL
    """The data loading strategy from the source (FULL or INCREMENTAL)."""
    source_watermark: t.Optional[str] = None
    """The column used to identify new or changed data for INCREMENTAL loads."""
    source_batch_size: t.Optional[int] = Field(default=None, gt=0)
    """The number of rows to fetch from the data source per round trip."""
    source_limit: t.Optional[int] = Field(default=None, gt=0)
    """The maximum number of rows to fetch from the data source."""

    SOURCE_ALIASES: t.ClassVar[t.Set[str]] = {
        "source_path",
        "source_table",
        "source_collection",
        "source_topic",
    }

    @field_validator("data_load_mode", mode="before")
    @classmethod
    def _default_data_load_mode_if_none(cls, v: t.Any) -> t.Any:
        return DataLoadMode.FULL if v is None else v

    @model_validator(mode='before')
    @classmethod
    def _normalize_and_validate_source(cls, data: t.Any) -> t.Any:
        if not isinstance(data, dict):
            return data  # Let Pydantic handle the basic type error

        data = dict(data)

        # Check for mutual exclusivity among non-None source definitions
        source_definition_fields = cls.SOURCE_ALIASES | {"source_query"}
        provided_source_definitions = {
            k for k in source_definition_fields if data.get(k) is not None
        }
        if len(provided_source_definitions) > 1:
            raise ValueError(
                f"Cannot set these source properties at once: {', '.join(sorted(provided_source_definitions))}."
            )

        # Drop None-valued alias keys so extra='forbid' does not reject them
        for alias_key in cls.SOURCE_ALIASES - {"source_path"}:
            if alias_key in data and data[alias_key] is None:
                data.pop(alias_key)

        # Get the single non-None alias that was used (e.g., 'source_topic')
        provided_aliases = {k for k in cls.SOURCE_ALIASES if data.get(k) is not None}
        if provided_aliases:
            alias_key = provided_aliases.pop()
            value = data.pop(alias_key)

            # Perform any specific normalization (like for topics)
            if alias_key == "source_topic":
                value = normalize_topic_list_to_str_validator(value)

            # Populate the canonical field
            data["source_path"] = value

        return data

    def get_source_path(self) -> t.Optional[str]:
        if self.source_path:
            return self.source_path

        if not self.source_query:
            return None

        try:
            return extract_main_table(self.source_query)
        except ValueError:
            # Query is valid but has no physical source table (e.g., SELECT 1, range())
            return None

    def build_source_expression(self, dialect: t.Optional[str] = None) -> t.Optional[t.Union[exp.Select, str]]:
        """
        Interprets the source fields and returns a SQLGlot expression or a string.
        """
        if self.source_query:
            return self.source_query

        if self.source_path:
            return exp.select('*').from_(exp.to_table(
                dialect_insensitive_tbl_name(self.source_path, dialect)
            ))

        return None


class JobSinkRelatedFields(BaseModel):
    sink_path: t.Optional[str] = None
    """The identifier for the data destination (can be a table, collection, topic, etc.)."""
    data_save_mode: DataSaveMode = DataSaveMode.APPEND
    """Supported processing schemes for saving data. See `DataSaveMode` enum for options."""
    sink_key: t.Optional[t.List[str]] = None
    """List of columns as unique key for upsert operations."""
    when_matched_filter: t.Optional[str] = None
    """`WHEN MATCHED AND {condition} THEN` in merge operation."""
    replace_query_kwargs: t.Optional[t.Dict[str, t.Any]] = None
    """Optional replace table properties."""

    SINK_ALIASES: t.ClassVar[t.Set[str]] = {
        "sink_path",
        "sink_table",
        "sink_collection",
        "sink_topic",
    }

    @field_validator("data_save_mode", mode="before")
    @classmethod
    def _default_data_save_mode_if_none(cls, v: t.Any) -> t.Any:
        return DataSaveMode.APPEND if v is None else v

    @field_validator("sink_key", mode="before")
    @classmethod
    def _normalize_sink_key_to_list(cls, v: t.Any) -> t.Any:
        """
        Allows sink_key to be provided as a single string (including comma-separated)
        and normalizes it into a list of non-blank strings.
        """
        if isinstance(v, str):
            return [key.strip() for key in v.split(",") if key.strip()]
        if isinstance(v, list):
            return [
                item.strip() if isinstance(item, str) else item
                for item in v
                if not isinstance(item, str) or item.strip()
            ]
        return v

    @model_validator(mode='before')
    @classmethod
    def _normalize_and_validate_sink(cls, data: t.Any) -> t.Any:
        if not isinstance(data, dict):
            return data  # Let Pydantic handle the basic type error

        data = dict(data)

        # Check for mutual exclusivity among non-None sink aliases
        provided_aliases = {k for k in cls.SINK_ALIASES if data.get(k) is not None}
        if len(provided_aliases) > 1:
            raise ValueError(
                f"Cannot set these sink properties at once: {', '.join(sorted(provided_aliases))}."
            )

        # Drop None-valued alias keys so extra='forbid' does not reject them
        for alias_key in cls.SINK_ALIASES - {"sink_path"}:
            if alias_key in data and data[alias_key] is None:
                data.pop(alias_key)

        # A sink is optional in some cases (like preview), so we don't check for its existence here.
        if provided_aliases:
            alias_key = provided_aliases.pop()
            value = data.pop(alias_key)

            # Perform any specific normalization (like for topics)
            if alias_key == "sink_topic":
                value = normalize_topic_list_to_str_validator(value)

            # Populate the canonical field
            data["sink_path"] = value

        return data

    @model_validator(mode='after')
    def _validate_merge_requires_key(self) -> "JobSinkRelatedFields":
        if self.data_save_mode == DataSaveMode.MERGE:
            if not self.sink_key:
                raise ValueError(f"`sink_key` must be provided when `data_save_mode` is '{DataSaveMode.MERGE}'.")
        return self

    def get_sink_path(self):
        return self.sink_path


class SeaTunnelFields(BaseModel):
    seatunnel_transform: t.Optional[t.Union[t.Dict[str, t.Any], t.List[t.Dict[str, t.Any]]]] = None
    """transform parameters for SeaTunnel."""
    seatunnel_env: t.Dict[str, StringOrInt] = {}
    """engine optional parameters for SeaTunnel."""

    @field_validator("seatunnel_env", mode="before")
    @classmethod
    def _default_seatunnel_env_if_none(cls, v: t.Any) -> t.Any:
        return {} if v is None else v


class JobPropertiesModel(
    BaseConfig,
    JobSourceRelatedFields,
    JobSinkRelatedFields,
    SeaTunnelFields
):
    job_id: t.Optional[t.Annotated[str, constr(strip_whitespace=True, min_length=1)]] = None
    """A unique, stable, and human-readable identifier for this job."""
    job_mode: JobMode = JobMode.BATCH
    """Whether the task is in BATCH or STREAMING mode."""
    spark_submit_options: t.Dict[str, CliOptionValue] = {}
    """A dictionary of parameters when submitting a Spark application using the `spark-submit` command."""
    spark_submit_env: t.Dict[str, str] = {}
    """Environment variables to set when running the Spark application."""

    @field_validator("spark_submit_options", mode="before")
    @classmethod
    def _default_spark_submit_options_if_none(cls, v: t.Any) -> t.Any:
        return {} if v is None else v

    @field_validator("spark_submit_env", mode="before")
    @classmethod
    def _coerce_spark_submit_env(cls, v: t.Any) -> t.Any:
        return coerce_env_dict(v)

    @field_validator("job_mode", mode="before")
    @classmethod
    def _normalize_job_mode(cls, v: t.Any) -> t.Any:
        if v is None:
            return JobMode.BATCH
        if isinstance(v, str) and v.strip().lower() in {"batch", "streaming", "stream"}:
            return JobMode.from_string(v)
        return v

    @model_validator(mode='before')
    @classmethod
    def _default_incremental_for_streaming(cls, data: t.Any) -> t.Any:
        """
        Defaults data_load_mode to INCREMENTAL if job_mode is STREAMING and
        data_load_mode is not explicitly set (or is None).
        """
        if isinstance(data, dict):
            data = dict(data)
            job_mode_raw = data.get("job_mode")
            resolved_mode: t.Optional[JobMode] = None
            if isinstance(job_mode_raw, JobMode):
                resolved_mode = job_mode_raw
            elif isinstance(job_mode_raw, str) and job_mode_raw.strip().lower() in {"batch", "streaming", "stream"}:
                resolved_mode = JobMode.from_string(job_mode_raw)
                data["job_mode"] = resolved_mode

            if resolved_mode == JobMode.STREAMING and data.get("data_load_mode") is None:
                logger.info("Defaulting data_load_mode to INCREMENTAL for STREAMING job.")
                data["data_load_mode"] = DataLoadMode.INCREMENTAL
        return data

    @model_validator(mode='after')
    def _validate_incremental_requires_job_id(self) -> "JobPropertiesModel":
        if self.data_load_mode == DataLoadMode.INCREMENTAL:
            if not self.job_id:
                raise ValueError(f"`job_id` must be provided when `data_load_mode` is '{DataLoadMode.INCREMENTAL}'.")
        return self


def job_properties_validator(value: t.Optional[t.Dict[str, t.Any]]) -> t.Dict[str, t.Any]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ConfigError(f"Job properties must be a dictionary, not {type(value)}")

    try:
        job_props_model = JobPropertiesModel.model_validate(value)
        return job_props_model.model_dump(exclude_none=True, by_alias=False)

    except ValidationError as e:
        error_messages = []
        # To avoid redundant generic type errors if multiple specific errors exist for a field
        processed_locs_for_generic_type_error = set()

        for error in e.errors():
            loc_tuple = error["loc"]
            # Construct location string, e.g., "field_name" or "parent_field.child_key"
            loc_str = ".".join(map(str, loc_tuple))
            err_type = error["type"]

            if err_type == "extra_forbidden":
                unknown_key = loc_tuple[0] if loc_tuple else "unknown_field_name"
                error_messages.append(f"Unknown property '{unknown_key}'.")
            elif err_type == "enum" and loc_str in _ENUM_FIELD_MAP:
                invalid_input_value = error["input"]
                enum_cls = _ENUM_FIELD_MAP[loc_str]
                allowed_enum_members = ", ".join(enum_cls._member_names_)
                if loc_str == "data_save_mode":
                    error_messages.append(
                        f"Unsupported save mode: {invalid_input_value}. Must be either of {allowed_enum_members}."
                    )
                else:
                    error_messages.append(
                        f"Unsupported value '{invalid_input_value}' for property '{loc_str}'. Must be one of: {allowed_enum_members}."
                    )
            elif err_type == "value_error":  # Catches ValueErrors from custom validators
                error_messages.append(error["msg"])
            # Generic message only for genuine type/parsing mismatches on a top-level field
            elif (
                len(loc_tuple) == 1
                and loc_str not in processed_locs_for_generic_type_error
                and (err_type.endswith("_type") or err_type.endswith("_parsing"))
            ):
                error_messages.append(
                    f"Unsupported value type: {type(error['input']).__name__} for property '{loc_str}'."
                )
                processed_locs_for_generic_type_error.add(loc_str)
            else:
                # Fallback for other Pydantic errors (e.g., constraints, nested structures)
                error_messages.append(f"Error at '{loc_str}': {error['msg']}")

        # Deduplicate and sort messages for consistent error reporting
        final_error_message = "; ".join(sorted(list(set(error_messages))))
        raise ConfigError(final_error_message) from e


class TransformationConfig(BaseConfig):
    name: str
    options: t.Dict[str, t.Any] = {}

    @field_validator("options", mode="before")
    @classmethod
    def _default_options_if_none(cls, v: t.Any) -> t.Any:
        return {} if v is None else v


def transformation_pipeline_validator(
    value: t.Optional[t.List[t.Union[TransformationConfig, str, t.Dict[str, t.Any]]]]
) -> t.List[TransformationConfig]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ConfigError(f"Transformation pipeline must be a list, not {type(value)}")

    result = []
    for transform in value:
        if isinstance(transform, TransformationConfig):
            result.append(transform)
        elif isinstance(transform, str):
            result.append(TransformationConfig(name=transform))
        elif isinstance(transform, dict):
            if not transform:
                raise ConfigError("Empty transformation entry is not allowed.")
            if "name" in transform or "options" in transform:
                try:
                    result.append(TransformationConfig.model_validate(transform))
                except ValidationError as e:
                    raise ConfigError(f"Invalid transformation config {transform}: {e}") from e
            else:
                for name, raw_opts in transform.items():
                    options = {} if raw_opts is None else raw_opts
                    if not isinstance(options, dict):
                        raise ConfigError(f"Transformation options must be a dictionary, not {type(options)}")
                    result.append(TransformationConfig(name=str(name), options=options))
        else:
            raise ConfigError(f"Unrecognized config: {transform}")

    return result