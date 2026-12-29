from __future__ import annotations
import importlib
import os
import typing as t

# Defensive default for S3-compatible gateways (e.g. older SeaweedFS versions) that
# reject or mishandle `aws-chunked` transfer encoding and CRC64NVME checksum trailers.
# Use setdefault so explicit caller/environment configuration is respected.
os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "WHEN_REQUIRED")
os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "WHEN_REQUIRED")

from pyiceberg.catalog import (
    AVAILABLE_CATALOGS,
    Catalog,
    CatalogType,
    PY_CATALOG_IMPL,
    TYPE,
    _check_required_catalog_properties,
    _import_catalog,
    infer_catalog_type,
)
from pyiceberg.catalog import load_catalog as load_base_catalog
from pyiceberg.exceptions import NotInstalledError
from pyiceberg.utils.config import Config

if t.TYPE_CHECKING:
    from pyiceberg.typedef import Properties, RecursiveDict

from engines.iceberg.catalog.properties import (
    SparkPropertiesTranslator,
    resolve_catalog_properties,
)

__all__ = [
    "EXTENDED_CATALOGS",
    "SparkPropertiesTranslator",
    "load_catalog",
]

_ENV_CONFIG = Config()


def load_rest(name: str, conf: Properties) -> Catalog:
    from engines.iceberg.catalog.rest import RestCatalog

    return RestCatalog(name, **conf)


def load_hive(name: str, conf: Properties) -> Catalog:
    try:
        from engines.iceberg.catalog.hive import HiveCatalog

        return HiveCatalog(name, **conf)
    except ImportError as exc:
        raise NotInstalledError("Apache Hive support not installed: pip install 'pyiceberg[hive]'") from exc


def load_glue(name: str, conf: Properties) -> Catalog:
    try:
        from engines.iceberg.catalog.glue import GlueCatalog

        return GlueCatalog(name, **conf)
    except ImportError as exc:
        raise NotInstalledError("AWS glue support not installed: pip install 'pyiceberg[glue]'") from exc


def load_dynamodb(name: str, conf: Properties) -> Catalog:
    try:
        from engines.iceberg.catalog.dynamodb import DynamoDbCatalog

        return DynamoDbCatalog(name, **conf)
    except ImportError as exc:
        raise NotInstalledError("AWS DynamoDB support not installed: pip install 'pyiceberg[dynamodb]'") from exc


def load_bigquery(name: str, conf: Properties) -> Catalog:
    try:
        from engines.iceberg.catalog.bigquery_metastore import BigQueryMetastoreCatalog

        return BigQueryMetastoreCatalog(name, **conf)
    except ImportError as exc:
        raise NotInstalledError("BigQuery support not installed: pip install 'pyiceberg[bigquery]'") from exc


def load_hadoop(name: str, conf: Properties) -> Catalog:
    from engines.iceberg.catalog.hadoop import HadoopCatalog

    return HadoopCatalog(name, **conf)


def load_jdbc(name: str, conf: Properties) -> Catalog:
    from engines.iceberg.catalog.jdbc import JDBCCatalog

    return JDBCCatalog(name, **conf)


def load_nessie(name: str, conf: Properties) -> Catalog:
    from engines.iceberg.catalog.nessie import NessieCatalog

    return NessieCatalog(name, **conf)


EXTENDED_CATALOGS: dict[str, t.Callable[[str, Properties], Catalog]] = {
    CatalogType.REST.value: load_rest,
    CatalogType.HIVE.value: load_hive,
    CatalogType.GLUE.value: load_glue,
    CatalogType.DYNAMODB.value: load_dynamodb,
    CatalogType.SQL.value: load_jdbc,
    CatalogType.BIGQUERY.value: load_bigquery,
    "hadoop": load_hadoop,
    "jdbc": load_jdbc,
    "nessie": load_nessie,
}


def _is_rest_catalog_impl(catalog_impl: str) -> bool:
    """Returns True if `catalog_impl` resolves to PyIceberg's RestCatalog or a subclass."""
    try:
        from pyiceberg.catalog.rest import RestCatalog as BaseRestCatalog

        module_path, class_name = catalog_impl.rsplit(".", 1)
        module = importlib.import_module(module_path)
        catalog_cls = getattr(module, class_name)
        return isinstance(catalog_cls, type) and issubclass(catalog_cls, BaseRestCatalog)
    except Exception:
        return False


def load_catalog(name: t.Optional[str] = None, **properties: t.Optional[str]) -> Catalog:
    if name is None:
        name = _ENV_CONFIG.get_default_catalog_name()

    raw_env = t.cast(t.Dict[str, t.Any], _ENV_CONFIG.get_catalog_config(name) or {})
    conf = resolve_catalog_properties(name, raw_env, t.cast(t.Dict[str, t.Any], properties))

    raw_catalog_impl = conf.get(PY_CATALOG_IMPL)
    catalog_impl = raw_catalog_impl.strip() if isinstance(raw_catalog_impl, str) else raw_catalog_impl
    if catalog_impl:
        conf[PY_CATALOG_IMPL] = catalog_impl
        raw_type = conf.get(TYPE)
        has_type = isinstance(raw_type, CatalogType) or (
            isinstance(raw_type, str) and bool(raw_type.strip())
        )
        if has_type:
            raise ValueError(
                "Must not set both catalog type and py-catalog-impl configurations, "
                f"but found type {raw_type} and py-catalog-impl {catalog_impl}"
            )
        conf.pop(TYPE, None)
        if not _is_rest_catalog_impl(catalog_impl):
            SparkPropertiesTranslator.apply_anonymous_fallback(conf)
        if catalog := _import_catalog(name, catalog_impl, conf):
            return catalog
        raise ValueError(f"Could not initialize Catalog: {catalog_impl}")
    conf.pop(PY_CATALOG_IMPL, None)

    provided_catalog_type = conf.get(TYPE)
    if isinstance(provided_catalog_type, CatalogType):
        catalog_type_str: t.Optional[str] = provided_catalog_type.value.lower()
        conf[TYPE] = provided_catalog_type.value
    elif isinstance(provided_catalog_type, str) and provided_catalog_type.strip():
        catalog_type_str = provided_catalog_type.strip().lower()
        conf[TYPE] = catalog_type_str
    elif provided_catalog_type is None or (
        isinstance(provided_catalog_type, str) and not provided_catalog_type.strip()
    ):
        conf.pop(TYPE, None)
        inferred = infer_catalog_type(name, t.cast("RecursiveDict", conf))
        catalog_type_str = inferred.value.lower() if inferred is not None else None
    else:
        catalog_type_str = None

    # Skip anonymous fallback for REST catalogs so /v1/config defaults/overrides and
    # per-table vended credentials returned by BaseRestCatalog are not shadowed.
    if catalog_type_str != CatalogType.REST.value:
        SparkPropertiesTranslator.apply_anonymous_fallback(conf)

    builtin_type: t.Optional[CatalogType] = None
    if catalog_type_str:
        try:
            builtin_type = CatalogType(catalog_type_str)
        except ValueError:
            builtin_type = None
        if builtin_type is not None:
            _check_required_catalog_properties(name, builtin_type, t.cast("RecursiveDict", conf))

    if catalog_type_str and catalog_type_str in EXTENDED_CATALOGS:
        return EXTENDED_CATALOGS[catalog_type_str](name, t.cast(dict[str, str], conf))

    if builtin_type is not None and builtin_type in AVAILABLE_CATALOGS:
        return AVAILABLE_CATALOGS[builtin_type](name, t.cast(dict[str, str], conf))

    return load_base_catalog(name, **t.cast(dict[str, t.Any], conf))
