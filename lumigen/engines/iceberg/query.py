from __future__ import annotations
import logging
import shutil
import tempfile
import typing as t
import uuid
import duckdb
import pyarrow as pa
from sqlglot import exp, parse_one
from sqlglot.dialects.dialect import Dialects
from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError, NoSuchViewError
from pyiceberg.expressions.visitors import bind as bind_iceberg_expr
from pyiceberg.table import (
    ALWAYS_TRUE,
    DataScan,
    _to_arrow_batch_reader_via_file_scan_tasks,
    _to_arrow_via_file_scan_tasks,
)
from pyiceberg.types import (
    BooleanType,
    DateType, TimeType, TimestampType, TimestamptzType,
    DoubleType, FloatType, IntegerType, LongType,
    StructType,
    UUIDType,
)
from pyiceberg.view.metadata import SQLViewRepresentation

if t.TYPE_CHECKING:
    from duckdb import DuckDBPyConnection, DuckDBPyRelation
    from sqlglot import DialectType
    from pyiceberg.catalog import Catalog
    from pyiceberg.schema import Schema
    from pyiceberg.table import Table as PyIcebergTable
    from pyiceberg.view import View as PyIcebergView
    from pyiceberg.expressions import BooleanExpression

from engines.iceberg.arrow import (
    DEFAULT_SPILL_THRESHOLD_BYTES,
    SpillableArrowBuffer,
    empty_arrow_table,
    make_temp_dir_prefix,
)
from engines.iceberg.dialect import IcebergDuckDB
from engines.iceberg.nan_rewrite import (
    collect_schema_path_info,
    collect_struct_field_orders,
    has_ordering_comparisons,
    rewrite_float_nan_comparisons,
)
from engines.iceberg.parser import IcebergSQLParser
from engines.iceberg.pushdown import try_native_iceberg_filter, build_select_pushdown_filter
from engines.iceberg.transaction import DMLOperation, WAPTransactionManager
from utils.sql import TablePushdownExtractor, visible_cte_map
from utils.collections import SQLIdentifierSet

logger = logging.getLogger(__name__)

_COMPACT_TYPES = (
    BooleanType,
    IntegerType, LongType, FloatType, DoubleType,
    DateType, TimeType, TimestampType, TimestamptzType,
    UUIDType,
)


def validate_duckdb_threads(duckdb_threads: t.Optional[int]) -> t.Optional[int]:
    """Validates an optional DuckDB worker thread count (>= 1, rejecting booleans)."""
    if duckdb_threads is not None:
        if isinstance(duckdb_threads, bool) or not isinstance(duckdb_threads, int) or duckdb_threads < 1:
            raise ValueError(f"duckdb_threads must be an integer >= 1, got {duckdb_threads!r}")
    return duckdb_threads


def strip_catalog_prefix(
    catalog: Catalog,
    identifier: str,
    *,
    lowercase: bool = False,
    is_namespace: bool = False,
) -> str:
    """Strips redundant leading catalog name when it is not a real multi-part namespace."""
    if "." not in identifier:
        return identifier
    parts = identifier.split(".")
    if is_namespace:
        if len(parts) < 2:
            return identifier
    elif len(parts) <= 2:
        return identifier
    cat_name = getattr(catalog, "name", None)
    if not cat_name:
        return identifier
    matches = (
        parts[0].lower() == cat_name.lower()
        if lowercase
        else parts[0] == cat_name
    )
    if not matches:
        return identifier
    ns_tuple = tuple(parts) if is_namespace else tuple(parts[:-1])
    is_real_namespace = False
    try:
        is_real_namespace = catalog.namespace_exists(ns_tuple)
    except Exception:
        pass
    return ".".join(parts[1:]) if not is_real_namespace else identifier


def iter_case_fallback_ids(identifier: str, lowercase_identifiers: bool) -> t.Iterator[str]:
    """Yields exact identifier, then preserved-namespace lower-leaf, then full lowercase when case-sensitive."""
    yield identifier
    if not lowercase_identifiers:
        seen = {identifier}
        if "." in identifier:
            ns, leaf = identifier.rsplit(".", 1)
            leaf_low = f"{ns}.{leaf.lower()}"
            if leaf_low not in seen:
                seen.add(leaf_low)
                yield leaf_low
        full_low = identifier.lower()
        if full_low not in seen:
            yield full_low


class DuckDBQueryEngine:
    """Bridges PyIceberg tables/views/uncommitted WAP writes into an embedded DuckDB session."""

    def __init__(
        self,
        catalog: Catalog,
        dialect: DialectType,
        batch_size: int = 8192,
        lowercase_identifiers: bool = False,
        default_namespace: t.Optional[str] = None,
        duckdb_threads: t.Optional[int] = None,
        spill_threshold_bytes: int = DEFAULT_SPILL_THRESHOLD_BYTES,
    ):
        self._catalog = catalog
        self._lowercase_identifiers = lowercase_identifiers
        self.dialect = dialect
        self.batch_size = batch_size
        self._duckdb_threads = validate_duckdb_threads(duckdb_threads)
        self._spill_threshold_bytes = spill_threshold_bytes
        self._txn: t.Optional[WAPTransactionManager] = None

        self._default_namespace: t.Optional[str] = None
        self._namespaces_cache: t.Optional[t.List[str]] = None
        self._table_cache: t.Dict[str, PyIcebergTable] = {}
        self._missing_tables: t.Set[str] = set()
        self._canonical_id_cache: t.Dict[t.Tuple[str, ...], str] = {}
        self._view_cache: t.Dict[str, t.Optional[PyIcebergView]] = {}
        self.default_namespace = default_namespace

        # Disable DuckDB's top_n optimizer so NULLS FIRST + LIMIT on Arrow scans never drops non-NULL rows
        duckdb_config: t.Dict[str, t.Any] = {"disabled_optimizers": "top_n"}
        if self._duckdb_threads is not None:
            duckdb_config["threads"] = self._duckdb_threads
        self._duckdb_conn = duckdb.connect(config=duckdb_config)
        self._registered_tables: t.Set[str] = set()
        self._temp_tables: t.Set[str] = set()
        self._temp_dir: t.Optional[str] = None

    @property
    def default_namespace(self) -> t.Optional[str]:
        return self._default_namespace

    @default_namespace.setter
    def default_namespace(self, value: t.Optional[str]) -> None:
        if value is None:
            new_ns = None
        else:
            clean = self.strip_catalog_prefix(value, is_namespace=True)
            new_ns = clean.lower() if self._lowercase_identifiers else clean
        if new_ns != self._default_namespace:
            self._default_namespace = new_ns
            for k in [k for k in self._table_cache if "." not in k]:
                self._table_cache.pop(k, None)
            for k in [k for k in self._view_cache if "." not in k]:
                self._view_cache.pop(k, None)
            for k in [k for k in self._missing_tables if "." not in k]:
                self._missing_tables.discard(k)

    @property
    def conn(self) -> DuckDBPyConnection:
        return self._duckdb_conn

    def bind_transaction(self, txn: WAPTransactionManager) -> None:
        self._txn = txn

    # ── Catalog Resolution & Per-Statement Caching ────────────────────────────

    def clear_caches(self) -> None:
        """Clears per-statement catalog/view/namespace caches.
        Used as WAPTransactionManager on_cleanup: do not clear DuckDB cursor state here
        so the last query result stays fetchable after commit()/rollback().
        """
        self._table_cache.clear()
        self._missing_tables.clear()
        self._canonical_id_cache.clear()
        self._view_cache.clear()
        self._namespaces_cache = None

    def get_namespaces(self) -> t.List[str]:
        if self._namespaces_cache is None:
            self._namespaces_cache = [
                self._catalog.namespace_to_string(ns)
                for ns in self._catalog.list_namespaces()
                if ns
            ]
        return self._namespaces_cache

    def canonical_table_id(self, iceberg_tbl: PyIcebergTable) -> str:
        ident = iceberg_tbl.name()
        if ident in self._canonical_id_cache:
            return self._canonical_id_cache[ident]
        resolved_ident = ident
        catalog_name = getattr(self._catalog, "name", None)
        catalog_matches = (
            isinstance(catalog_name, str) and ident[0].lower() == catalog_name.lower()
            if self._lowercase_identifiers
            else catalog_name == ident[0]
        )
        if len(ident) > 2 and catalog_matches:
            is_real_namespace = False
            try:
                is_real_namespace = self._catalog.namespace_exists(ident[:-1])
            except Exception:
                pass
            if not is_real_namespace:
                resolved_ident = ident[1:]
        name = ".".join(resolved_ident)
        canonical = name.lower() if self._lowercase_identifiers else name
        self._canonical_id_cache[ident] = canonical
        return canonical

    def _has_cached_table_name(self, cand: str) -> bool:
        target_lower = cand.lower()
        if "." in target_lower:
            return any(k.lower() == target_lower for k in self._table_cache)
        return any(
            k.lower() == target_lower or k.lower().endswith(f".{target_lower}")
            for k in self._table_cache
        )

    def has_cached_table(self, table_name: str) -> bool:
        """Checks if a physical table (even reached via an expanded Iceberg View) was loaded."""
        if self._has_cached_table_name(table_name):
            return True
        stripped = self.strip_catalog_prefix(table_name)
        return stripped != table_name and self._has_cached_table_name(stripped)

    @staticmethod
    def _evict_cache_entries(cache: t.Dict[str, t.Any], identifier: str) -> None:
        key_lower = identifier.lower()
        leaf = key_lower.rsplit(".", 1)[-1]
        for k in list(cache.keys()):
            kl = k.lower()
            if (
                kl == key_lower
                or kl.endswith(f".{key_lower}")
                or ("." not in kl and kl == leaf)
                or ("." not in key_lower and kl.endswith(f".{leaf}"))
            ):
                cache.pop(k, None)

    def evict_table_cache(self, identifier: str) -> None:
        for ident in dict.fromkeys((identifier, self.strip_catalog_prefix(identifier))):
            self._evict_cache_entries(self._table_cache, ident)
            key_lower = ident.lower()
            leaf = key_lower.rsplit(".", 1)[-1]
            for k in list(self._missing_tables):
                kl = k.lower()
                if (
                    kl == key_lower
                    or kl.endswith(f".{key_lower}")
                    or ("." not in kl and kl == leaf)
                    or ("." not in key_lower and kl.endswith(f".{leaf}"))
                ):
                    self._missing_tables.discard(k)

    def evict_view_cache(self, identifier: str) -> None:
        for ident in dict.fromkeys((identifier, self.strip_catalog_prefix(identifier))):
            self._evict_cache_entries(self._view_cache, ident)

    def strip_catalog_prefix(self, identifier: str, *, is_namespace: bool = False) -> str:
        """Strips redundant leading catalog name when it is not a real multi-part namespace."""
        return strip_catalog_prefix(
            self._catalog,
            identifier,
            lowercase=self._lowercase_identifiers,
            is_namespace=is_namespace,
        )

    def load_table(self, identifier: str, refresh: bool = False) -> PyIcebergTable:
        if identifier in self._table_cache:
            tbl = self._table_cache[identifier]
            return tbl.refresh() if refresh else tbl
        if self._lowercase_identifiers and identifier.lower() in self._table_cache:
            tbl = self._table_cache[identifier.lower()]
            return tbl.refresh() if refresh else tbl

        lookup_id = self.strip_catalog_prefix(identifier)
        if lookup_id != identifier:
            if lookup_id in self._table_cache:
                tbl = self._table_cache[lookup_id]
                self._table_cache[identifier] = tbl
                return tbl.refresh() if refresh else tbl
            if self._lowercase_identifiers and lookup_id.lower() in self._table_cache:
                tbl = self._table_cache[lookup_id.lower()]
                self._table_cache[identifier] = tbl
                return tbl.refresh() if refresh else tbl

        miss_key = lookup_id.lower() if self._lowercase_identifiers else lookup_id
        if not refresh and miss_key in self._missing_tables:
            raise NoSuchTableError(f"Table does not exist: {identifier}")

        resolved_id = None
        if "." in lookup_id:
            resolved_id = lookup_id
        elif self.default_namespace:
            # Strict scoping: never fall through to other namespaces when USE <ns> is active
            resolved_id = f"{self.default_namespace}.{lookup_id}"
        else:
            namespaces = self.get_namespaces()
            candidates = [lookup_id]
            if not self._lowercase_identifiers and lookup_id != lookup_id.lower():
                candidates.append(lookup_id.lower())
            for cand_name in candidates:
                for ns in namespaces:
                    candidate = f"{ns}.{cand_name}"
                    if self._catalog.table_exists(candidate):
                        resolved_id = candidate
                        break
                if resolved_id is not None:
                    break
            if resolved_id is None:
                self._missing_tables.add(miss_key)
                raise NoSuchTableError(f"Table does not exist: {identifier}")

        try:
            tbl = self._catalog.load_table(resolved_id)
        except NoSuchTableError as first_err:
            fallback_cands = list(iter_case_fallback_ids(resolved_id, self._lowercase_identifiers))[1:]
            tbl = None
            for cand_id in fallback_cands:
                if cand_id in self._table_cache:
                    cached = self._table_cache[cand_id]
                    tbl = cached.refresh() if refresh else cached
                    break
                try:
                    tbl = self._catalog.load_table(cand_id)
                    break
                except NoSuchTableError:
                    continue
            if tbl is None:
                self._missing_tables.add(miss_key)
                raise first_err

        canonical_id = self.canonical_table_id(tbl)
        self._missing_tables.discard(miss_key)
        self._table_cache[identifier] = tbl
        self._table_cache[lookup_id] = tbl
        self._table_cache[resolved_id] = tbl
        self._table_cache[canonical_id] = tbl
        return tbl

    def try_load_view(self, identifier: str) -> t.Optional[PyIcebergView]:
        """Attempts to load an Iceberg View from the catalog, returning None if unsupported or not found."""
        if identifier in self._view_cache:
            return self._view_cache[identifier]

        lookup_id = self.strip_catalog_prefix(identifier)
        if lookup_id != identifier and lookup_id in self._view_cache:
            view = self._view_cache[lookup_id]
            self._view_cache[identifier] = view
            return view

        def _iter_candidates() -> t.Iterator[str]:
            if "." in lookup_id:
                yield from iter_case_fallback_ids(lookup_id, self._lowercase_identifiers)
                return
            if self.default_namespace:
                yield from iter_case_fallback_ids(
                    f"{self.default_namespace}.{lookup_id}", self._lowercase_identifiers
                )
                return
            candidates = [lookup_id]
            if not self._lowercase_identifiers and lookup_id != lookup_id.lower():
                candidates.append(lookup_id.lower())
            for cand_name in candidates:
                for ns in self.get_namespaces():
                    yield f"{ns}.{cand_name}"

        for candidate in _iter_candidates():
            if candidate in self._view_cache:
                view = self._view_cache[candidate]
                if view is not None:
                    self._view_cache[identifier] = view
                    self._view_cache[lookup_id] = view
                    return view
                continue
            try:
                view = self._catalog.load_view(candidate)
                self._view_cache[identifier] = view
                self._view_cache[lookup_id] = view
                self._view_cache[candidate] = view
                return view
            except (NotImplementedError, AttributeError):
                self._view_cache[identifier] = None
                self._view_cache[lookup_id] = None
                return None
            except (NoSuchViewError, NoSuchNamespaceError):
                self._view_cache[candidate] = None
                continue

        self._view_cache[identifier] = None
        self._view_cache[lookup_id] = None
        return None

    # ── DuckDB Temp Table Registry ────────────────────────────────────────────

    def _ensure_temp_directory(self) -> str:
        if self._temp_dir is None:
            self._temp_dir = tempfile.mkdtemp(prefix=make_temp_dir_prefix("duckdb"))
            escaped = self._temp_dir.replace("'", "''")
            self._duckdb_conn.execute(f"SET temp_directory = '{escaped}'")
        return self._temp_dir

    def register_temp_table(self, name: str, data: t.Any) -> None:
        self._duckdb_conn.register(name, data)
        self._registered_tables.add(name)

    def register_batch_stream(
        self,
        name: str,
        target_schema: pa.Schema,
        batches: t.Iterable[pa.RecordBatch],
    ) -> None:
        """Registers batches as a zero-copy pa.Table up to spill_threshold_bytes, then spills to a DuckDB TEMP TABLE."""
        threshold = (
            self._spill_threshold_bytes
            if self._spill_threshold_bytes > 0
            else DEFAULT_SPILL_THRESHOLD_BYTES
        )
        qname = name.replace('"', '""')
        scratch_name = f"__iceberg_spill_batch_{uuid.uuid4().hex}"
        buffered_batches: t.List[pa.RecordBatch] = []
        buffered_bytes = 0
        spilled = False
        scratch_registered = False

        try:
            def _flush_buffered() -> None:
                nonlocal spilled, scratch_registered, buffered_bytes
                if not spilled:
                    self._ensure_temp_directory()
                    empty_tbl = empty_arrow_table(target_schema)
                    self._duckdb_conn.register(scratch_name, empty_tbl)
                    scratch_registered = True
                    self._duckdb_conn.execute(
                        f'CREATE TEMP TABLE "{qname}" AS SELECT * FROM "{scratch_name}" WHERE 1=0'
                    )
                    self._temp_tables.add(name)
                    spilled = True
                self._duckdb_conn.register(
                    scratch_name, pa.Table.from_batches(buffered_batches, schema=target_schema)
                )
                scratch_registered = True
                self._duckdb_conn.execute(f'INSERT INTO "{qname}" SELECT * FROM "{scratch_name}"')
                buffered_batches.clear()
                buffered_bytes = 0

            for batch in batches:
                if batch.num_rows == 0:
                    continue
                target_batches = (
                    (batch.cast(target_schema),)
                    if batch.schema != target_schema
                    else (batch,)
                )
                for cb in target_batches:
                    if cb.num_rows == 0:
                        continue
                    buffered_batches.append(cb)
                    buffered_bytes += cb.nbytes
                    if buffered_bytes > threshold:
                        _flush_buffered()
            if spilled and buffered_batches:
                _flush_buffered()
        finally:
            if scratch_registered:
                try:
                    self._duckdb_conn.unregister(scratch_name)
                except duckdb.CatalogException:
                    pass

        if not spilled:
            pa_tbl = (
                pa.Table.from_batches(buffered_batches, schema=target_schema)
                if buffered_batches
                else empty_arrow_table(target_schema)
            )
            self.register_temp_table(name, pa_tbl)

    def replace_temp_table(self, name: str, data: t.Any) -> None:
        if name in self._temp_tables:
            qname = name.replace('"', '""')
            try:
                self._duckdb_conn.execute(f'DROP TABLE IF EXISTS "{qname}"')
            except duckdb.Error:
                pass
            self._temp_tables.discard(name)
        try:
            self._duckdb_conn.unregister(name)
        except duckdb.CatalogException:
            pass
        self._duckdb_conn.register(name, data)
        self._registered_tables.add(name)

    def clear_registered_tables(self, exclude: t.Optional[t.Iterable[str]] = None) -> None:
        excluded = set(exclude) if exclude else set()
        for tbl in list(self._temp_tables):
            if tbl in excluded:
                continue
            qname = tbl.replace('"', '""')
            try:
                self._duckdb_conn.execute(f'DROP TABLE IF EXISTS "{qname}"')
            except duckdb.Error:
                pass
            self._temp_tables.discard(tbl)
        for tbl in list(self._registered_tables):
            if tbl in excluded:
                continue
            try:
                self._duckdb_conn.unregister(tbl)
            except duckdb.CatalogException:
                pass
            self._registered_tables.discard(tbl)

    def close(self) -> None:
        self.clear_registered_tables()
        self.clear_caches()
        self._duckdb_conn.close()
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    # ── View Expansion, Pushdowns & Table Registration ────────────────────────

    @staticmethod
    def _visible_cte_map(node: exp.Expression) -> t.Dict[str, exp.CTE]:
        """Returns mapping of lowercase visible CTE alias -> exp.CTE (innermost scope wins)."""
        return visible_cte_map(node)

    @staticmethod
    def _visible_cte_names(node: exp.Expression) -> t.Set[str]:
        """Returns CTE aliases visible in the scope containing `node`."""
        return set(DuckDBQueryEngine._visible_cte_map(node).keys())

    @staticmethod
    def _has_fixed_matching_projections(view_ast: exp.Expression, expected_len: int) -> bool:
        """Returns True iff `view_ast` has an explicit non-`*` SELECT list matching `expected_len`."""
        node = view_ast
        while isinstance(node, exp.SetOperation):
            node = node.this
        if not isinstance(node, exp.Select) or len(node.expressions) != expected_len:
            return False
        for proj in node.expressions:
            if isinstance(proj, exp.Star):
                return False
            if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                return False
        return True

    def _expand_views_in_ast(
        self,
        parsed_ast: exp.Expression,
        exclude_ids: t.Set[int],
        _visited: t.Optional[t.Set[str]] = None,
    ) -> None:
        """Recursively replaces Iceberg View references in the AST with their SQL subqueries."""
        visited = _visited or set()

        # Use self.dialect by default; only override when a view was explicitly saved by a foreign engine
        foreign_dialects = {
            "trino": Dialects.TRINO,
            "trino-sql": Dialects.TRINO,
            "presto": Dialects.PRESTO,
            "duckdb": Dialects.DUCKDB,
            "snowflake": Dialects.SNOWFLAKE,
            "postgres": Dialects.POSTGRES,
        }

        for table_exp in list(parsed_ast.find_all(exp.Table)):
            if id(table_exp) in exclude_ids or not table_exp.name:
                continue
            if not table_exp.db and not table_exp.catalog and (
                table_exp.name.lower() in self._visible_cte_names(table_exp)
                or table_exp.name in self._registered_tables
                or table_exp.name in self._temp_tables
            ):
                continue

            origin_name = IcebergSQLParser.extract_table_name(table_exp, dialect=self.dialect, lowercase=self._lowercase_identifiers)

            # Fast path: try loading as a physical table (warms self._table_cache with zero extra catalog calls)
            try:
                self.load_table(origin_name)
                continue
            except NoSuchTableError:
                pass

            view = self.try_load_view(origin_name)
            if view is None:
                continue

            view_key = ".".join(view.name()).lower()
            if view_key in visited:
                raise ValueError(f"Circular view reference detected involving '{view_key}'.")

            current_ver = view.current_version()
            reps_by_dialect = {vrep.root.dialect.lower(): vrep.root for vrep in current_ver.representations}

            chosen_rep: t.Optional[SQLViewRepresentation] = None
            for pref in ("databricks", "spark", "spark-sql", "duckdb"):
                if pref in reps_by_dialect:
                    chosen_rep = reps_by_dialect[pref]
                    break
            if chosen_rep is None and current_ver.representations:
                chosen_rep = current_ver.representations[0].root
            if chosen_rep is None:
                raise ValueError(f"Iceberg view '{view_key}' has no SQL representation.")

            src_dialect = foreign_dialects.get(chosen_rep.dialect.lower(), self.dialect)
            view_ast = parse_one(chosen_rep.sql, dialect=src_dialect)

            # Qualify unqualified tables inside the view using the view's default_namespace
            ns_parts = list(current_ver.default_namespace or ())
            if ns_parts:
                for inner_tbl in view_ast.find_all(exp.Table):
                    if (
                        inner_tbl.name
                        and not inner_tbl.db
                        and not inner_tbl.catalog
                        and inner_tbl.name.lower() not in self._visible_cte_names(inner_tbl)
                    ):
                        if len(ns_parts) >= 2:
                            inner_tbl.set("catalog", exp.Identifier(this=".".join(ns_parts[:-1]), quoted=False))
                            inner_tbl.set("db", exp.Identifier(this=ns_parts[-1], quoted=False))
                        else:
                            inner_tbl.set("db", exp.Identifier(this=ns_parts[0], quoted=False))

            # Recursively expand any nested views referenced inside this view
            self._expand_views_in_ast(view_ast, exclude_ids=set(), _visited=visited | {view_key})

            # Preserve existing alias (including column aliases like `AS v(a, b)`), or default to view name
            existing_alias = table_exp.args.get("alias")
            target_alias_name = table_exp.name
            if existing_alias is None and (table_exp.db or table_exp.catalog):
                tbl_name_lower = table_exp.name.lower()
                tbl_db_lower = (table_exp.db or "").lower()
                tbl_cat_lower = (table_exp.catalog or "").lower()
                enclosing_scope = table_exp.find_ancestor(exp.Select, exp.Update, exp.Delete)
                if enclosing_scope is not None:
                    has_leaf_collision = False
                    has_direct_collision = False
                    has_db_name_cat_collision = False
                    for rel in enclosing_scope.find_all(exp.Table, exp.Subquery):
                        if rel is not table_exp and rel.alias_or_name.lower() == tbl_name_lower:
                            has_leaf_collision = True
                            if rel.find_ancestor(exp.Select, exp.Update, exp.Delete) is enclosing_scope:
                                has_direct_collision = True
                                if (
                                    tbl_cat_lower
                                    and isinstance(rel, exp.Table)
                                    and not rel.alias
                                    and (rel.db or "").lower() == tbl_db_lower
                                    and (rel.catalog or "").lower() != tbl_cat_lower
                                ):
                                    has_db_name_cat_collision = True
                    if has_leaf_collision:
                        target_alias_name = f"__view_{uuid.uuid4().hex[:12]}"

                    def _is_shadowed_in_inner_scope(col: exp.Column, qual_slot: str = "table") -> bool:
                        if qual_slot == "table":
                            check_db = (col.db or "").lower()
                            check_cat = (col.catalog or "").lower()
                        elif qual_slot == "db":
                            check_db = (col.catalog or "").lower()
                            check_cat = ""
                        else:
                            check_db = ""
                            check_cat = ""
                        has_qualifiers = bool(check_db or check_cat)
                        sc = col.find_ancestor(exp.Select, exp.Update, exp.Delete)
                        while sc is not None and sc is not enclosing_scope:
                            from_exp = sc.args.get("from_") or sc.args.get("from")
                            rels: t.List[exp.Expression] = [from_exp.this] if isinstance(from_exp, exp.From) else []
                            rels.extend(j.this for j in (sc.args.get("joins") or []))
                            for rel in rels:
                                if not isinstance(rel, (exp.Table, exp.Subquery)):
                                    continue
                                if rel.alias_or_name.lower() == tbl_name_lower:
                                    if not has_qualifiers:
                                        return True
                                    if (
                                        isinstance(rel, exp.Table)
                                        and not rel.alias
                                        and (not check_db or (rel.db or "").lower() == tbl_db_lower)
                                        and (not check_cat or (rel.catalog or "").lower() == tbl_cat_lower)
                                    ):
                                        return True
                            sc = sc.parent.find_ancestor(exp.Select, exp.Update, exp.Delete) if sc.parent else None
                        return False

                    for col in enclosing_scope.find_all(exp.Column):
                        if (
                            col.table
                            and col.table.lower() == tbl_name_lower
                            and (
                                (
                                    (col.db or "").lower() == tbl_db_lower
                                    and (col.catalog or "").lower() == tbl_cat_lower
                                )
                                or (
                                    tbl_db_lower
                                    and (col.db or "").lower() == tbl_db_lower
                                    and not col.catalog
                                    and not has_db_name_cat_collision
                                )
                                or (not col.db and not col.catalog and not has_direct_collision)
                            )
                            and not _is_shadowed_in_inner_scope(col, qual_slot="table")
                        ):
                            if has_leaf_collision:
                                col.set("table", exp.Identifier(this=target_alias_name, quoted=True))
                            col.set("db", None)
                            col.set("catalog", None)
                        elif (
                            tbl_db_lower
                            and (not tbl_cat_lower or not has_db_name_cat_collision)
                            and col.db
                            and col.db.lower() == tbl_name_lower
                            and (col.catalog or "").lower() == tbl_db_lower
                            and not _is_shadowed_in_inner_scope(col, qual_slot="db")
                        ):
                            # 4-part struct ref on qualified unaliased view (e.g. `db.v.meta.k`)
                            if has_leaf_collision:
                                col.set("db", exp.Identifier(this=target_alias_name, quoted=True))
                            col.set("catalog", None)
                        elif (
                            has_leaf_collision
                            and not has_direct_collision
                            and col.db
                            and col.db.lower() == tbl_name_lower
                            and not col.catalog
                            and not _is_shadowed_in_inner_scope(col, qual_slot="db")
                        ):
                            # 3-part struct ref on colliding unaliased view (e.g. `v.meta.k`)
                            col.set("db", exp.Identifier(this=target_alias_name, quoted=True))
                        elif (
                            has_leaf_collision
                            and not has_direct_collision
                            and col.catalog
                            and col.catalog.lower() == tbl_name_lower
                            and not _is_shadowed_in_inner_scope(col, qual_slot="catalog")
                        ):
                            # 4-part struct ref on colliding unaliased view (e.g. `v.a.b.c`)
                            col.set("catalog", exp.Identifier(this=target_alias_name, quoted=True))

            alias_node = (
                existing_alias.copy()
                if existing_alias is not None
                else exp.TableAlias(this=exp.Identifier(this=target_alias_name, quoted=True))
            )
            # Quote declared view schema column names when projection count is fixed (skip SELECT * views so DROP COLUMN survives)
            if (
                not alias_node.columns
                and view.schema().fields
                and self._has_fixed_matching_projections(view_ast, len(view.schema().fields))
            ):
                alias_node.set(
                    "columns",
                    [exp.Identifier(this=f.name, quoted=True) for f in view.schema().fields],
                )
            pivots = table_exp.args.get("pivots")
            sample = table_exp.args.get("sample")
            laterals = table_exp.args.get("laterals")
            subquery = exp.Subquery(
                this=view_ast,
                alias=alias_node,
                pivots=[p.copy() for p in pivots] if pivots else None,
                sample=sample.copy() if sample is not None else None,
                laterals=[lat.copy() for lat in laterals] if laterals else None,
            )
            table_exp.replace(subquery)

    def _extract_selected_fields(
        self,
        parsed_ast: exp.Expression,
        extractor: TablePushdownExtractor,
        tbl_dict: t.Dict[int, t.Tuple[str, str, t.Any, str]],
        exclude_ids: t.Set[int],
    ) -> t.Dict[int, t.Tuple[str, ...]]:
        """Extracts per-table column projections to push down into Iceberg Parquet scans."""
        # USING / NATURAL JOIN columns are not exp.Column nodes -> disable pruning safely
        for join in parsed_ast.find_all(exp.Join):
            if join.args.get("using") or str(join.args.get("method") or "").upper() == "NATURAL":
                return {tid: ("*",) for tid in tbl_dict}

        # Scope exp.Star per-SELECT block so `SELECT * FROM cte_or_view` still prunes inner Parquet scans
        star_table_ids: t.Set[int] = set()
        for star in parsed_ast.find_all(exp.Star):
            parent = star.parent
            if isinstance(parent, exp.Count):
                continue
            elif isinstance(parent, exp.Column) and parent.table:
                # Qualified star: `t.*` -> only disable pruning for table `t`
                target_tbl = extractor.get_table_for_column(parent)
                if target_tbl is not None and id(target_tbl) in tbl_dict:
                    star_table_ids.add(id(target_tbl))
            elif isinstance(parent, exp.Select):
                # Unqualified `SELECT *` -> only disable pruning for direct physical tables in this SELECT's FROM/JOIN
                from_exp = parent.args.get("from_") or parent.args.get("from")
                sources = [from_exp.this] if isinstance(from_exp, exp.From) else []
                sources.extend(j.this for j in (parent.args.get("joins") or []))
                for src in sources:
                    if isinstance(src, exp.Table) and id(src) in tbl_dict:
                        star_table_ids.add(id(src))
            else:
                # Exotic star usage (e.g. function(*)) -> safe global fallback
                return {tid: ("*",) for tid in tbl_dict}

        # PIVOT/UNPIVOT can consume value, pivot, and grouping columns omitted from the outer SELECT list
        for pivot in parsed_ast.find_all(exp.Pivot):
            if isinstance(pivot.parent, exp.Table) and id(pivot.parent) in tbl_dict:
                star_table_ids.add(id(pivot.parent))
            if pivot.this is not None:
                for t_node in pivot.this.find_all(exp.Table):
                    if id(t_node) in tbl_dict:
                        star_table_ids.add(id(t_node))
            if isinstance(pivot.parent, exp.Subquery):
                for t_node in pivot.parent.find_all(exp.Table):
                    if id(t_node) in tbl_dict:
                        star_table_ids.add(id(t_node))

        cols_by_tid: t.Dict[int, t.Set[str]] = {tid: set() for tid in tbl_dict}

        excluded_aliases_by_scope: t.Dict[t.Any, t.Set[str]] = {}
        for tbl in parsed_ast.find_all(exp.Table):
            if id(tbl) in exclude_ids:
                sc = tbl.find_ancestor(*extractor.scope_types)
                excluded_aliases_by_scope.setdefault(id(sc) if sc else "root", set()).add(tbl.alias_or_name.lower())

        def _is_visible_non_physical_alias(col_node: exp.Column) -> bool:
            tbl_lower = col_node.table.lower()
            curr_sc = col_node.find_ancestor(*extractor.scope_types)
            while True:
                sc_id = id(curr_sc) if curr_sc else "root"
                if not col_node.db and not col_node.catalog and tbl_lower in excluded_aliases_by_scope.get(sc_id, ()):
                    return True
                if not col_node.db and not col_node.catalog and tbl_lower in extractor.non_physical_aliases_by_scope.get(sc_id, ()):
                    return True
                if curr_sc and curr_sc.parent:
                    curr_sc = curr_sc.parent.find_ancestor(*extractor.scope_types)
                else:
                    return False

        # Precompute direct physical tables, table columns, SELECT-list aliases, and LATERAL/non-physical column aliases per SELECT block
        direct_tids_by_sel: t.Dict[int, t.Set[int]] = {}
        aliases_by_sel: t.Dict[int, t.Set[str]] = {}
        non_phys_col_aliases_by_sel: t.Dict[int, t.Set[str]] = {}
        has_opaque_non_phys_by_sel: t.Dict[int, bool] = {}
        table_node_by_tid: t.Dict[int, exp.Table] = {
            id(tbl): tbl for tbl in parsed_ast.find_all(exp.Table) if id(tbl) in tbl_dict
        }
        schema_fields_by_tid: t.Dict[int, t.Tuple[t.Any, ...]] = {
            tid: self.load_table(origin_table).schema().fields
            for tid, (origin_table, _, _, _) in tbl_dict.items()
        }
        table_cols_lower_by_tid: t.Dict[int, t.Set[str]] = {
            tid: {f.name.lower() for f in fields}
            for tid, fields in schema_fields_by_tid.items()
        }
        struct_cols_lower_by_tid: t.Dict[int, t.Set[str]] = {
            tid: {f.name.lower() for f in fields if isinstance(f.field_type, StructType)}
            for tid, fields in schema_fields_by_tid.items()
        }
        for sel in parsed_ast.find_all(exp.Select):
            sid = id(sel)
            from_exp = sel.args.get("from_") or sel.args.get("from")
            sources = [from_exp.this] if isinstance(from_exp, exp.From) else []
            sources.extend(j.this for j in (sel.args.get("joins") or []))
            direct_tids_by_sel[sid] = {id(s) for s in sources if isinstance(s, exp.Table) and id(s) in tbl_dict}
            aliases_by_sel[sid] = {
                e.alias.lower() for e in sel.expressions if isinstance(e, exp.Alias) and e.alias
            }
            np_col_aliases: t.Set[str] = set()
            has_opaque_np = False
            np_rels: t.List[exp.Expression] = list(sel.args.get("laterals") or [])
            for src in sources:
                if isinstance(src, exp.Expression):
                    if not (isinstance(src, exp.Table) and id(src) in tbl_dict):
                        np_rels.append(src)
                    for lat in (src.args.get("laterals") or ()):
                        np_rels.append(lat)
            for rel in np_rels:
                rel_before = len(np_col_aliases)
                explicit_alias_cols: t.List[str] = []
                for ta_owner in (rel, rel.this if isinstance(rel, exp.Lateral) and isinstance(rel.this, exp.Expression) else None):
                    if ta_owner is None:
                        continue
                    ta = ta_owner.args.get("alias")
                    if isinstance(ta, exp.TableAlias) and ta.columns:
                        for c_id in ta.columns:
                            if c_id.name:
                                cname_l = c_id.name.lower()
                                np_col_aliases.add(cname_l)
                                explicit_alias_cols.append(cname_l)
                inner_rel = rel.this if isinstance(rel, exp.Lateral) else rel
                if isinstance(inner_rel, exp.Subquery) and isinstance(inner_rel.this, exp.Select):
                    sub_exprs = inner_rel.this.expressions
                    sub_has_star = any(
                        isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))
                        for e in sub_exprs
                    )
                    if sub_has_star:
                        has_opaque_np = True
                    else:
                        # Table-column aliases (AS sub(z)) overwrite the positional inner SELECT names.
                        tail_exprs = sub_exprs[len(explicit_alias_cols):] if explicit_alias_cols else sub_exprs
                        for e in tail_exprs:
                            if e.output_name:
                                np_col_aliases.add(e.output_name.lower())
                elif len(np_col_aliases) == rel_before:
                    has_opaque_np = True
            non_phys_col_aliases_by_sel[sid] = np_col_aliases
            has_opaque_non_phys_by_sel[sid] = has_opaque_np

        # DuckDB dynamic column selectors like COLUMNS('.*') require full schema projection
        cols_node_types = tuple(c for c in (getattr(exp, "Columns", None), exp.Anonymous) if c is not None)
        for col_fn in parsed_ast.find_all(*cols_node_types):
            if isinstance(col_fn, exp.Anonymous) and col_fn.name.lower() != "columns":
                continue
            sel = col_fn.find_ancestor(exp.Select)
            if sel is not None:
                star_table_ids.update(direct_tids_by_sel.get(id(sel), ()))

        for col_exp in parsed_ast.find_all(exp.Column):
            table_exp = extractor.get_table_for_column(col_exp)
            if (
                table_exp is not None
                and not col_exp.table
                and not col_exp.db
                and not col_exp.catalog
                and id(table_exp) in table_cols_lower_by_tid
                and col_exp.name.lower() not in table_cols_lower_by_tid[id(table_exp)]
            ):
                # Unqualified correlated reference to an outer scope column that does not exist on the inner table
                table_exp = None
            if table_exp is not None:
                tid = id(table_exp)
                if tid in exclude_ids or tid not in cols_by_tid:
                    continue
                # 3-part struct access (e.g. `t.point.x` or `a.b.c` inside exp.Dot) -> disable pruning for this table
                if (
                    isinstance(col_exp.parent, exp.Dot)
                    or (col_exp.table and col_exp.table.lower() != table_exp.alias_or_name.lower())
                    or (col_exp.db and table_exp.alias)
                ):
                    star_table_ids.add(tid)
                    continue
                cols_by_tid[tid].add(col_exp.name)
            elif col_exp.table:
                if col_exp.db:
                    db_lower = col_exp.db.lower()
                    cat_lower = col_exp.catalog.lower() if col_exp.catalog else None
                    tbl_lower = col_exp.table.lower()
                    matched_struct_tids: t.List[int] = []
                    matched_non_phys = False
                    scan_sel = col_exp.find_ancestor(exp.Select)
                    while scan_sel is not None:
                        for tid in direct_tids_by_sel.get(id(scan_sel), ()):
                            if tid in exclude_ids:
                                continue
                            tnode = table_node_by_tid.get(tid)
                            if tnode is None:
                                continue
                            name_match = (
                                tnode.alias_or_name.lower() == db_lower
                                or (tnode.name and tnode.name.lower() == db_lower)
                            )
                            cat_match = cat_lower is None or (tnode.db and tnode.db.lower() == cat_lower)
                            if name_match and cat_match and tbl_lower in struct_cols_lower_by_tid.get(tid, ()):
                                matched_struct_tids.append(tid)
                        if matched_struct_tids:
                            break
                        sc_id = id(scan_sel)
                        if cat_lower is None and (
                            db_lower in excluded_aliases_by_scope.get(sc_id, ())
                            or db_lower in extractor.non_physical_aliases_by_scope.get(sc_id, ())
                        ):
                            matched_non_phys = True
                            break
                        scan_sel = scan_sel.parent.find_ancestor(exp.Select) if scan_sel.parent else None
                    if matched_struct_tids:
                        for tid in matched_struct_tids:
                            cols_by_tid[tid].add(col_exp.table)
                        continue
                    if matched_non_phys:
                        continue
                elif not col_exp.catalog:
                    sel = col_exp.find_ancestor(exp.Select)
                    sc_id = id(sel) if sel else "root"
                    tbl_lower = col_exp.table.lower()
                    if (
                        tbl_lower not in excluded_aliases_by_scope.get(sc_id, ())
                        and tbl_lower not in extractor.non_physical_aliases_by_scope.get(sc_id, ())
                    ):
                        matched_struct_tids = [
                            tid
                            for tid in direct_tids_by_sel.get(id(sel), ())
                            if tbl_lower in struct_cols_lower_by_tid.get(tid, ())
                        ]
                        if matched_struct_tids:
                            for tid in matched_struct_tids:
                                cols_by_tid[tid].add(col_exp.table)
                            continue
                if not _is_visible_non_physical_alias(col_exp):
                    scan_sel = col_exp.find_ancestor(exp.Select)
                    if scan_sel is None:
                        return {tid: ("*",) for tid in tbl_dict}
                    while scan_sel is not None:
                        star_table_ids.update(direct_tids_by_sel.get(id(scan_sel), ()))
                        scan_sel = scan_sel.parent.find_ancestor(exp.Select) if scan_sel.parent else None
            else:
                # Unqualified column not directly resolved to a physical table
                sel = col_exp.find_ancestor(exp.Select)
                if sel is None:
                    # e.g. ORDER BY col on a top-level UNION -> already projected by branch SELECTs
                    continue
                col_lower = col_exp.name.lower()
                if col_lower in aliases_by_sel.get(id(sel), ()):
                    clause = col_exp.find_ancestor(exp.Order, exp.Group, exp.Having, exp.Qualify)
                    if clause is not None and clause.parent is sel:
                        if not any(col_lower in table_cols_lower_by_tid.get(tid, ()) for tid in direct_tids_by_sel.get(id(sel), ())):
                            anc_sel = sel.find_ancestor(exp.Select)
                            while anc_sel is not None:
                                for anc_tid in direct_tids_by_sel.get(id(anc_sel), ()):
                                    if col_lower in table_cols_lower_by_tid.get(anc_tid, ()):
                                        cols_by_tid[anc_tid].add(col_exp.name)
                                anc_sel = anc_sel.find_ancestor(exp.Select)
                            continue
                # Non-physical relation output columns (e.g. LATERAL/UNNEST column aliases) need no extra physical scan cols
                is_direct_physical_col = any(
                    col_lower in table_cols_lower_by_tid.get(tid, ())
                    for tid in direct_tids_by_sel.get(id(sel), ())
                )
                if col_lower in non_phys_col_aliases_by_sel.get(id(sel), ()) and not is_direct_physical_col:
                    continue
                # Resolve unqualified references across clean scopes (e.g. physical column in a LATERAL join or outer scope)
                resolved_scopes: t.List[int] = []
                blocked_by_opaque = False
                scan_sel: t.Optional[exp.Select] = sel
                while scan_sel is not None:
                    ssid = id(scan_sel)
                    matching_tids = [
                        tid for tid in direct_tids_by_sel.get(ssid, ())
                        if col_lower in table_cols_lower_by_tid.get(tid, ())
                    ]
                    if matching_tids:
                        if has_opaque_non_phys_by_sel.get(ssid, False):
                            blocked_by_opaque = True
                            break
                        resolved_scopes.extend(matching_tids)
                        break
                    if (
                        col_lower in non_phys_col_aliases_by_sel.get(ssid, ())
                        and not has_opaque_non_phys_by_sel.get(ssid, False)
                    ):
                        resolved_scopes = []
                        break
                    if has_opaque_non_phys_by_sel.get(ssid, False):
                        blocked_by_opaque = True
                        break
                    scan_sel = scan_sel.find_ancestor(exp.Select)
                if not blocked_by_opaque and (resolved_scopes or scan_sel is not None):
                    for tid in resolved_scopes:
                        cols_by_tid[tid].add(col_exp.name)
                    continue
                # Only disable pruning for physical tables actually in scope (including correlated ancestors)
                curr_sel: t.Optional[exp.Select] = sel
                while curr_sel is not None:
                    star_table_ids.update(direct_tids_by_sel.get(id(curr_sel), ()))
                    curr_sel = curr_sel.find_ancestor(exp.Select)

        result: t.Dict[int, t.Tuple[str, ...]] = {}
        for tid in tbl_dict:
            if tid in star_table_ids:
                result[tid] = ("*",)
                continue
            schema_fields = schema_fields_by_tid[tid]
            valid_names = SQLIdentifierSet(f.name for f in schema_fields)
            referenced = cols_by_tid[tid]
            if not referenced:
                # e.g. SELECT COUNT(*) FROM tbl -> pick narrowest fixed-width column instead of column 0
                if schema_fields:
                    smallest = min(
                        schema_fields,
                        key=lambda f: next(
                            (i for i, t_cls in enumerate(_COMPACT_TYPES) if isinstance(f.field_type, t_cls)),
                            len(_COMPACT_TYPES),
                        ),
                    )
                    result[tid] = (smallest.name,)
                else:
                    result[tid] = ("*",)
            elif all(c in valid_names for c in referenced):
                result[tid] = tuple(valid_names.get(c) for c in referenced)
            else:
                # Unmatched name (e.g. nested struct field reference) -> safe fallback
                result[tid] = ("*",)
        return result

    @staticmethod
    def _execute_data_scan(
        data_scan: DataScan,
        projected_schema: Schema,
        materialize: bool,
    ) -> t.Union[pa.Table, pa.RecordBatchReader]:
        """Projects time-travel/branch scans onto the table's current schema when schema evolution occurred."""
        if data_scan.snapshot_id is not None:
            snap = data_scan.snapshot()
            if snap is not None and snap.schema_id != data_scan.table_metadata.current_schema_id:
                tasks = data_scan.plan_files()
                if materialize:
                    return _to_arrow_via_file_scan_tasks(data_scan, projected_schema, tasks)
                return _to_arrow_batch_reader_via_file_scan_tasks(data_scan, projected_schema, tasks)
        return data_scan.to_arrow() if materialize else data_scan.to_arrow_batch_reader()

    def register_single_table(
        self,
        origin_table: str,
        temp_table: str,
        condition: t.Union[str, exp.Expression, BooleanExpression, None] = None,
        selected_fields: t.Tuple[str, ...] = ("*",),
        materialize: bool = False,
        schema_only: bool = False,
        scan_limit: t.Optional[int] = None,
        table_alias: t.Optional[str] = None,
        target_qualifiers: t.Optional[t.Tuple[str, ...]] = None,
    ) -> t.Optional[pa.Table]:
        iceberg_tbl = self.load_table(origin_table)
        canonical_id = self.canonical_table_id(iceberg_tbl)
        full_schema = iceberg_tbl.schema()

        if selected_fields and "*" not in selected_fields:
            projected_schema = full_schema.select(*selected_fields, case_sensitive=False)
            arrow_schema = projected_schema.as_arrow()
            projected_col_names = [f.name for f in arrow_schema]
        else:
            selected_fields = ("*",)
            projected_schema = full_schema
            arrow_schema = full_schema.as_arrow()
            projected_col_names = None

        if schema_only or scan_limit == 0:
            empty_tbl = empty_arrow_table(arrow_schema)
            self.register_temp_table(temp_table, empty_tbl)
            return empty_tbl if materialize else None

        # JIT WAP flush for partial overwrites
        if self._txn is not None and self._txn.flush_if_partial_ops(canonical_id):
            iceberg_tbl = self.load_table(canonical_id)

        state = self._txn.get_state(canonical_id) if self._txn is not None else None
        is_overwritten = False
        uncommitted_sources: t.List[t.Union[pa.Table, SpillableArrowBuffer]] = []
        if state:
            for op in state.ops_queue:
                if op.action in (DMLOperation.OVERWRITE, DMLOperation.TRUNCATE):
                    is_overwritten = True
                    uncommitted_sources.clear()
                if op.action in (DMLOperation.OVERWRITE, DMLOperation.APPEND):
                    if op.data is not None:
                        tbl_data = op.data.select(projected_col_names) if projected_col_names else op.data
                        uncommitted_sources.append(tbl_data)
                    elif op.data_buffer is not None and op.data_buffer.total_rows > 0:
                        if materialize or not op.data_buffer.spilled:
                            buf_tbl = op.data_buffer.to_table()
                            if buf_tbl is not None and buf_tbl.num_rows > 0:
                                tbl_data = buf_tbl.select(projected_col_names) if projected_col_names else buf_tbl
                                uncommitted_sources.append(tbl_data)
                        else:
                            uncommitted_sources.append(op.data_buffer)

        base_reader = None
        started_empty = bool(
            state and not state.wap_branch_created and not state.flushed_to_main and state.initial_snapshot_id is None
        )
        if not is_overwritten and not started_empty:
            # Scan the WAP branch if it exists, otherwise main
            branch_target = self._txn.txn_id if (self._txn is not None and state and state.wap_branch_created) else "main"
            scan_kwargs: t.Dict[str, t.Any] = {"selected_fields": selected_fields, "case_sensitive": False}
            if scan_limit is not None and not uncommitted_sources:
                scan_kwargs["limit"] = scan_limit
            curr_snap = iceberg_tbl.current_snapshot()
            curr_snap_id = curr_snap.snapshot_id if curr_snap is not None else None
            if (
                branch_target == "main"
                and state
                and not state.flushed_to_main
                and state.initial_snapshot_id is not None
                and state.initial_snapshot_id != curr_snap_id
            ):
                scan_kwargs["snapshot_id"] = state.initial_snapshot_id

            is_ast_or_str = isinstance(condition, (str, exp.Expression))
            resolved_filter = (
                build_select_pushdown_filter(
                    condition,
                    table_alias,
                    iceberg_tbl,
                    self.dialect,
                    target_qualifiers=target_qualifiers,
                )
                if is_ast_or_str
                else condition
            )
            if resolved_filter is not None:
                try:
                    data_scan = iceberg_tbl.scan(row_filter=resolved_filter, **scan_kwargs)
                    if not is_ast_or_str:
                        # Bind eagerly for raw BooleanExpression callers so schema/type mismatches fall back cleanly
                        bind_iceberg_expr(full_schema, data_scan.row_filter, case_sensitive=False)
                except Exception as e:
                    logger.debug(f"Row filter pushdown skipped for '{origin_table}' ({resolved_filter}): {e}")
                    data_scan = iceberg_tbl.scan(**scan_kwargs)
            else:
                data_scan = iceberg_tbl.scan(**scan_kwargs)

            if branch_target != "main":
                data_scan = data_scan.use_ref(branch_target)

            # Materialize prevents stream exhaustion when evaluating MERGE conditions sequentially
            base_reader = self._execute_data_scan(data_scan, projected_schema, materialize)

        if materialize and not uncommitted_sources and base_reader is not None:
            self.register_temp_table(temp_table, base_reader)
            return base_reader

        has_spilled_buf = any(isinstance(src, SpillableArrowBuffer) for src in uncommitted_sources)
        # Always read Iceberg batches on the caller thread so DuckDB never drives PyIceberg's
        # RecordBatchReader on PyArrow's global IO thread pool (which deadlocks under concurrency).
        if not materialize and base_reader is None and not has_spilled_buf:
            pa_sources = [
                tbl if tbl.schema == arrow_schema else tbl.cast(arrow_schema)
                for tbl in (t.cast(pa.Table, src) for src in uncommitted_sources)
            ]
            combined_tbl = (
                (pa_sources[0] if len(pa_sources) == 1 else pa.concat_tables(pa_sources))
                if pa_sources
                else empty_arrow_table(arrow_schema)
            )
            self.register_temp_table(temp_table, combined_tbl)
            return None

        target_schema = base_reader.schema if base_reader is not None else arrow_schema
        if materialize:
            tables_to_concat = []
            if base_reader is not None:
                tables_to_concat.append(base_reader)
            for src in uncommitted_sources:
                pa_src = t.cast(pa.Table, src)
                tables_to_concat.append(pa_src if pa_src.schema == target_schema else pa_src.cast(target_schema))
            combined = (
                (tables_to_concat[0] if len(tables_to_concat) == 1 else pa.concat_tables(tables_to_concat))
                if tables_to_concat
                else empty_arrow_table(target_schema)
            )
            self.register_temp_table(temp_table, combined)
            return combined

        def combined_batches() -> t.Iterator[pa.RecordBatch]:
            if base_reader is not None:
                for batch in base_reader:
                    yield batch
            for src in uncommitted_sources:
                if isinstance(src, SpillableArrowBuffer):
                    for chunk in src.iter_tables():
                        proj_chunk = chunk.select(projected_col_names) if projected_col_names else chunk
                        for batch in proj_chunk.to_batches(max_chunksize=self.batch_size):
                            yield batch if batch.schema == target_schema else batch.cast(target_schema)
                else:
                    for batch in src.to_batches(max_chunksize=self.batch_size):
                        yield batch if batch.schema == target_schema else batch.cast(target_schema)

        self.register_batch_stream(temp_table, target_schema, combined_batches())
        return None

    rewrite_float_nan_comparisons = staticmethod(rewrite_float_nan_comparisons)

    def register_tables_for_ast(
        self,
        parsed_ast: exp.Expression,
        exclude_table_exp_ids: t.Optional[t.Set[int]] = None,
        materialize: bool = False,
        schema_only: bool = False,
        extra_float_cols_by_alias: t.Optional[t.Dict[str, t.Set[str]]] = None,
        extra_all_cols_by_alias: t.Optional[t.Dict[str, t.Set[str]]] = None,
        extra_non_numeric_cols_by_alias: t.Optional[t.Dict[str, t.Set[str]]] = None,
    ) -> None:
        exclude_ids = exclude_table_exp_ids or set()
        self._expand_views_in_ast(parsed_ast, exclude_ids)

        tbl_dict = {}
        target_quals_by_tid: t.Dict[int, t.Tuple[str, ...]] = {}
        extractor = TablePushdownExtractor(parsed_ast)
        tbl_pushdowns = extractor.extract()
        for tbl_pushdown in tbl_pushdowns:
            table_exp: exp.Table = tbl_pushdown.table_node
            if id(table_exp) in exclude_ids:
                continue

            origin_table = IcebergSQLParser.extract_table_name(
                table_exp, dialect=self.dialect, lowercase=self._lowercase_identifiers
            )
            temp_table = f"temp_{uuid.uuid4().hex}"
            tbl_dict[id(table_exp)] = (origin_table, temp_table, tbl_pushdown.condition_node, table_exp.alias_or_name)
            if not table_exp.alias:
                q_parts = tuple(p.lower() for p in (table_exp.catalog, table_exp.db, table_exp.name) if p)
                if len(q_parts) >= 2:
                    target_quals_by_tid[id(table_exp)] = q_parts

        selected_fields_map = self._extract_selected_fields(parsed_ast, extractor, tbl_dict, exclude_ids)
        scan_limit = IcebergSQLParser.extract_pushable_limit(parsed_ast, len(tbl_dict)) if not schema_only else None

        needs_nan_rewrite = has_ordering_comparisons(parsed_ast)
        float_cols_by_tid: t.Dict[int, t.Set[str]] = {}
        non_numeric_cols_by_tid: t.Dict[int, t.Set[str]] = {}
        all_cols_by_tid: t.Dict[int, t.Set[str]] = {}
        ordered_cols_by_tid: t.Dict[int, t.List[t.Tuple[t.Optional[str], str, t.Set[str], t.Set[str], t.Set[str]]]] = {}
        struct_orders_by_tid: t.Dict[int, t.Dict[str, t.List[str]]] = {}
        if needs_nan_rewrite:
            for tid, (origin_table, _, _, _) in tbl_dict.items():
                tbl_fields = self.load_table(origin_table).schema().fields
                fcols, nncols, acols, ocols = collect_schema_path_info(tbl_fields)
                if fcols:
                    float_cols_by_tid[tid] = fcols
                if nncols:
                    non_numeric_cols_by_tid[tid] = nncols
                all_cols_by_tid[tid] = acols
                ordered_cols_by_tid[tid] = ocols
                s_orders = collect_struct_field_orders(tbl_fields)
                if s_orders:
                    struct_orders_by_tid[tid] = s_orders

        # Note: columns in AST are modified in-place
        for column_exp in parsed_ast.find_all(exp.Column):
            if column_exp.table:
                table_exp = extractor.get_table_for_column(column_exp)
                if table_exp and id(table_exp) in tbl_dict:
                    temp_name = tbl_dict[id(table_exp)][1]
                    if not table_exp.alias or column_exp.table.lower() != table_exp.alias.lower():
                        column_exp.args["catalog"] = None
                        column_exp.args["db"] = None
                        column_exp.args["table"] = exp.Identifier(this=temp_name, quoted=False)
                elif table_exp is None and (column_exp.db or column_exp.catalog):
                    # Rewrite 3/4-part struct column refs (e.g. `st_tbl.meta.k` or `db.st_tbl.meta.k`) on unaliased tables
                    col_db_lower = (column_exp.db or "").lower()
                    col_cat_lower = (column_exp.catalog or "").lower()
                    lead_qual = col_cat_lower or col_db_lower
                    curr_scope = column_exp.find_ancestor(*extractor.scope_types)
                    while True:
                        scope_id = id(curr_scope) if curr_scope else "root"
                        scope_tables = extractor.tables_by_scope.get(scope_id, ())
                        unaliased_tables = [
                            tbl
                            for tbl in scope_tables
                            if not tbl.alias and id(tbl) in tbl_dict
                        ]
                        matched_tbl: t.Optional[exp.Table] = None
                        rewrite_part: t.Optional[str] = None
                        if col_cat_lower and col_db_lower:
                            cat_matches = [
                                tbl for tbl in unaliased_tables
                                if (tbl.db or "").lower() == col_cat_lower and tbl.name.lower() == col_db_lower
                            ]
                            if len(cat_matches) == 1:
                                matched_tbl, rewrite_part = cat_matches[0], "db"
                            elif not cat_matches:
                                leaf_matches = [tbl for tbl in unaliased_tables if tbl.name.lower() == col_cat_lower]
                                if len(leaf_matches) == 1:
                                    matched_tbl, rewrite_part = leaf_matches[0], "catalog"
                        elif col_db_lower and not col_cat_lower:
                            leaf_matches = [tbl for tbl in unaliased_tables if tbl.name.lower() == col_db_lower]
                            if len(leaf_matches) == 1:
                                matched_tbl, rewrite_part = leaf_matches[0], "db"

                        if matched_tbl is not None and rewrite_part is not None:
                            temp_name = tbl_dict[id(matched_tbl)][1]
                            if rewrite_part == "db":
                                column_exp.args["catalog"] = None
                                column_exp.args["db"] = exp.Identifier(this=temp_name, quoted=False)
                            else:
                                column_exp.args["catalog"] = exp.Identifier(this=temp_name, quoted=False)
                            break

                        if (
                            any(tbl.alias and tbl.alias.lower() == lead_qual for tbl in scope_tables)
                            or lead_qual in extractor.non_physical_aliases_by_scope.get(scope_id, ())
                        ):
                            break

                        if curr_scope and curr_scope.parent:
                            curr_scope = curr_scope.parent.find_ancestor(*extractor.scope_types)
                        else:
                            break

        # Note: tables in AST are modified in-place
        for tbl_pushdown in tbl_pushdowns:
            table_exp: exp.Table = tbl_pushdown.table_node
            if id(table_exp) in exclude_ids:
                continue

            temp_table = tbl_dict[id(table_exp)][1]
            table_exp.args["catalog"] = None
            table_exp.args["db"] = None
            table_exp.args["this"] = exp.Identifier(this=temp_table, quoted=False)

        if needs_nan_rewrite:
            self.rewrite_float_nan_comparisons(
                parsed_ast,
                extractor=extractor,
                float_cols_by_tid=float_cols_by_tid,
                float_cols_by_alias=extra_float_cols_by_alias,
                all_cols_by_tid=all_cols_by_tid,
                all_cols_by_alias=extra_all_cols_by_alias,
                non_numeric_cols_by_tid=non_numeric_cols_by_tid,
                non_numeric_cols_by_alias=extra_non_numeric_cols_by_alias,
                ordered_cols_by_tid=ordered_cols_by_tid,
                struct_orders_by_tid=struct_orders_by_tid,
            )

        for tid, (origin_table, temp_table, condition_node, table_alias) in tbl_dict.items():
            if temp_table not in self._registered_tables and temp_table not in self._temp_tables:
                self.register_single_table(
                    origin_table,
                    temp_table,
                    condition_node,
                    selected_fields=selected_fields_map.get(tid, ("*",)),
                    materialize=materialize,
                    schema_only=schema_only,
                    scan_limit=scan_limit,
                    table_alias=table_alias,
                    target_qualifiers=target_quals_by_tid.get(tid),
                )

    # ── Query Execution ───────────────────────────────────────────────────────

    def build_select_relation(self, select_exp: exp.Query, schema_only: bool = False) -> DuckDBPyRelation:
        """Returns a lazy DuckDBPyRelation whose .to_arrow_reader() streams without eager full materialization."""
        select_copy = select_exp.copy()
        self.register_tables_for_ast(select_copy, schema_only=schema_only)
        return self._duckdb_conn.sql(select_copy.sql(IcebergDuckDB))

    def _try_fast_count(self, select_exp: exp.Query) -> t.Optional[DuckDBPyConnection]:
        """Metadata-only fast path for simple `SELECT COUNT(*) FROM tbl [WHERE pushable_filter]`."""
        if not isinstance(select_exp, exp.Select) or len(select_exp.expressions) != 1:
            return None
        if any(
            select_exp.args.get(k)
            for k in ("joins", "group", "having", "distinct", "order", "limit", "offset", "qualify", "windows", "with_", "laterals", "sample", "pivots")
        ):
            return None

        from_exp = select_exp.args.get("from_") or select_exp.args.get("from")
        if not isinstance(from_exp, exp.From) or not isinstance(from_exp.this, exp.Table):
            return None
        table_node: exp.Table = from_exp.this
        if isinstance(table_node.this, exp.Func) or not table_node.name:
            return None
        if table_node.args.get("sample") or table_node.args.get("pivots"):
            return None
        if select_exp.find(exp.Lateral, exp.TableSample, exp.Pivot):
            return None

        proj = select_exp.expressions[0]
        count_node = proj.this if isinstance(proj, exp.Alias) else proj
        if not isinstance(count_node, exp.Count) or count_node.expressions or count_node.args.get("distinct"):
            return None
        if not (isinstance(count_node.this, exp.Star) or (isinstance(count_node.this, exp.Literal) and count_node.this.is_int)):
            return None

        origin_name = IcebergSQLParser.extract_table_name(table_node, dialect=self.dialect, lowercase=self._lowercase_identifiers)
        try:
            iceberg_tbl = self.load_table(origin_name)
        except NoSuchTableError:
            return None

        canonical_id = self.canonical_table_id(iceberg_tbl)
        state = self._txn.get_state(canonical_id) if self._txn is not None else None
        where_exp = select_exp.args.get("where")

        native_filter = None
        if where_exp is not None:
            t_quals: t.Optional[t.Tuple[str, ...]] = None
            if not table_node.alias:
                q_parts = tuple(p.lower() for p in (table_node.catalog, table_node.db, table_node.name) if p)
                if len(q_parts) >= 2:
                    t_quals = q_parts
            native_filter = try_native_iceberg_filter(
                where_exp, table_node.alias_or_name, iceberg_tbl, self.dialect, target_qualifiers=t_quals
            )
            if native_filter is None:
                return None

        extra_rows = 0
        skip_base_scan = False
        if state and state.ops_queue:
            if where_exp is not None:
                return None
            # Scan backwards to find if a full wipe shadows earlier partial ops, then sum forward without concat
            start_idx = 0
            for idx in range(len(state.ops_queue) - 1, -1, -1):
                op = state.ops_queue[idx]
                if op.action in (DMLOperation.OVERWRITE, DMLOperation.TRUNCATE) and op.overwrite_filter == ALWAYS_TRUE:
                    start_idx = idx
                    break
            for op in state.ops_queue[start_idx:]:
                if op.action == DMLOperation.APPEND and (op.data is not None or op.data_buffer is not None):
                    extra_rows += op.data.num_rows if op.data is not None else op.data_buffer.total_rows
                elif (
                    op.action == DMLOperation.OVERWRITE
                    and op.overwrite_filter == ALWAYS_TRUE
                    and (op.data is not None or op.data_buffer is not None)
                ):
                    skip_base_scan = True
                    extra_rows = op.data.num_rows if op.data is not None else op.data_buffer.total_rows
                elif op.action == DMLOperation.TRUNCATE and op.overwrite_filter == ALWAYS_TRUE:
                    skip_base_scan = True
                    extra_rows = 0
                else:
                    return None

        total = extra_rows
        started_empty = bool(
            state and not state.wap_branch_created and not state.flushed_to_main and state.initial_snapshot_id is None
        )
        if not skip_base_scan and not started_empty:
            counted_via_summary = False
            if where_exp is None:
                if self._txn is not None and state and state.wap_branch_created:
                    snap = iceberg_tbl.metadata.snapshot_by_name(self._txn.txn_id)
                elif state and not state.wap_branch_created and not state.flushed_to_main and state.initial_snapshot_id is not None:
                    snap = iceberg_tbl.metadata.snapshot_by_id(state.initial_snapshot_id)
                else:
                    snap = iceberg_tbl.current_snapshot()

                if snap is None:
                    counted_via_summary = True
                elif snap.summary is not None:
                    total_records = snap.summary.get("total-records")
                    delete_files = snap.summary.get("total-delete-files", "0")
                    pos_deletes = snap.summary.get("total-position-deletes", "0")
                    eq_deletes = snap.summary.get("total-equality-deletes", "0")
                    if (
                        total_records is not None
                        and int(delete_files) == 0
                        and int(pos_deletes) == 0
                        and int(eq_deletes) == 0
                    ):
                        total += int(total_records)
                        counted_via_summary = True

            if not counted_via_summary:
                scan_kwargs: t.Dict[str, t.Any] = {}
                curr_snap = iceberg_tbl.current_snapshot()
                curr_snap_id = curr_snap.snapshot_id if curr_snap is not None else None
                if (
                    state
                    and not state.wap_branch_created
                    and not state.flushed_to_main
                    and state.initial_snapshot_id is not None
                    and state.initial_snapshot_id != curr_snap_id
                ):
                    scan_kwargs["snapshot_id"] = state.initial_snapshot_id
                scan = (
                    iceberg_tbl.scan(row_filter=native_filter, case_sensitive=False, **scan_kwargs)
                    if native_filter is not None
                    else iceberg_tbl.scan(**scan_kwargs)
                )
                if self._txn is not None and state and state.wap_branch_created:
                    scan = scan.use_ref(self._txn.txn_id)
                tasks = list(scan.plan_files())
                # Only use metadata fast path when EVERY task can be answered purely from file stats (0 Parquet I/O)
                if any(task.residual != ALWAYS_TRUE or len(task.delete_files) > 0 for task in tasks):
                    return None
                total += sum(task.file.record_count for task in tasks)

        col_alias = proj.alias if isinstance(proj, exp.Alias) else count_node.sql(Dialects.DUCKDB)
        count_tbl = pa.Table.from_arrays([pa.array([total], type=pa.int64())], names=[col_alias])
        temp_view = "__iceberg_fast_count"
        self.register_temp_table(temp_view, count_tbl)
        return self._duckdb_conn.execute(f'SELECT * FROM "{temp_view}"')

    def execute_select(self, select_exp: exp.Query) -> DuckDBPyConnection:
        fast_result = self._try_fast_count(select_exp)
        if fast_result is not None:
            return fast_result
        select_copy = select_exp.copy()
        self.register_tables_for_ast(select_copy)
        return self._duckdb_conn.execute(select_copy.sql(IcebergDuckDB))