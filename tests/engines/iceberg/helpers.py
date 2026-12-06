from pathlib import Path
import shutil
import tempfile
import time
import typing as t
import unittest
import uuid

from pyiceberg.catalog import PropertiesUpdateSummary
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchViewError, ViewAlreadyExistsError
from pyiceberg.schema import Schema
from pyiceberg.typedef import Identifier
from pyiceberg.view import View
from pyiceberg.view.metadata import ViewHistoryEntry, ViewMetadata, ViewVersion

from engines.iceberg.client import IcebergCursor


class ViewCapableSqlCatalog(SqlCatalog):
    """SqlCatalog subclass with an in-memory Iceberg View store for end-to-end testing."""

    def __init__(self, name: str, **properties: t.Any):
        super().__init__(name, **properties)
        self._views: t.Dict[t.Tuple[str, ...], View] = {}

    def _norm_ident(self, identifier: t.Union[str, Identifier]) -> t.Tuple[str, ...]:
        parts = self.identifier_to_tuple(identifier)
        if len(parts) > 1 and parts[0] == self.name:
            parts = parts[1:]
        return parts

    def create_view(
        self,
        identifier: t.Union[str, Identifier],
        schema: Schema,
        view_version: ViewVersion,
        location: t.Optional[str] = None,
        properties: t.Dict[str, str] = {},
    ) -> View:
        parts = self._norm_ident(identifier)
        ns = parts[:-1]
        if ns and not self.namespace_exists(ns):
            raise NoSuchNamespaceError(f"Namespace does not exist: {ns}")
        if parts in self._views:
            raise ViewAlreadyExistsError(f"View already exists: {parts}")

        now_ms = int(time.time() * 1000)
        version_id = getattr(view_version, "version_id", 1) or 1
        version = ViewVersion(
            version_id=version_id,
            timestamp_ms=getattr(view_version, "timestamp_ms", now_ms) or now_ms,
            schema_id=schema.schema_id,
            summary=view_version.summary,
            representations=view_version.representations,
            default_catalog=view_version.default_catalog,
            default_namespace=view_version.default_namespace,
        )
        metadata = ViewMetadata(
            view_uuid=str(uuid.uuid4()),
            format_version=1,
            location=location or f"{self.properties.get('warehouse', '')}/{'/'.join(parts)}",
            schemas=[schema],
            current_version_id=version_id,
            versions=[version],
            version_log=[ViewHistoryEntry(timestamp_ms=version.timestamp_ms, version_id=version_id)],
            properties=dict(properties),
        )
        view = View(identifier=parts, metadata=metadata)
        self._views[parts] = view
        return view

    def load_view(self, identifier: t.Union[str, Identifier]) -> View:
        parts = self._norm_ident(identifier)
        if parts not in self._views:
            raise NoSuchViewError(f"View does not exist: {'.'.join(parts)}")
        return self._views[parts]

    def view_exists(self, identifier: t.Union[str, Identifier]) -> bool:
        return self._norm_ident(identifier) in self._views

    def list_views(self, namespace: t.Union[str, Identifier]) -> t.List[Identifier]:
        ns = self._norm_ident(namespace)
        if ns and not self.namespace_exists(ns):
            raise NoSuchNamespaceError(f"Namespace does not exist: {ns}")
        return [k for k in self._views if k[:-1] == ns]

    def drop_view(self, identifier: t.Union[str, Identifier]) -> None:
        parts = self._norm_ident(identifier)
        if parts not in self._views:
            raise NoSuchViewError(f"View does not exist: {'.'.join(parts)}")
        del self._views[parts]

    def update_namespace_properties(
        self,
        namespace: t.Union[str, Identifier],
        removals: t.Optional[t.Set[str]] = None,
        updates: t.Optional[t.Dict[str, str]] = None,
    ) -> PropertiesUpdateSummary:
        return super().update_namespace_properties(namespace, removals=removals, updates=updates)


class IcebergTestCase(unittest.TestCase):
    DEFAULT_NAMESPACE = "db"

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_iceberg_")).as_posix()
        self.catalog = ViewCapableSqlCatalog(
            "default",
            **{
                "uri": f"sqlite:///{self.tmpdir}/catalog.db",
                "warehouse": f"file://{self.tmpdir}/warehouse",
            },
        )
        self.catalog.create_namespace(self.DEFAULT_NAMESPACE)
        self.cursor = self.make_cursor()

    def tearDown(self) -> None:
        try:
            self.cursor.close()
        finally:
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def make_cursor(
        self,
        flush_threshold_bytes: int = 128 * 1024 * 1024,
        lowercase_identifiers: bool = False,
        default_namespace: t.Optional[str] = None,
        partition_overwrite_mode: t.Literal["static", "dynamic"] = "static",
    ) -> IcebergCursor:
        return IcebergCursor(
            catalog=self.catalog,
            flush_threshold_bytes=flush_threshold_bytes,
            lowercase_identifiers=lowercase_identifiers,
            default_namespace=default_namespace,
            partition_overwrite_mode=partition_overwrite_mode,
        )
