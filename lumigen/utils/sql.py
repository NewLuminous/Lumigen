from __future__ import annotations
import typing as t
import functools
from dataclasses import dataclass, field
from collections import defaultdict
from sqlglot import exp, parse_one, ParseError, Dialect
from sqlglot.errors import TokenError

if t.TYPE_CHECKING:
    from core._typing import TableName
    from sqlglot import DialectType


def parse_into_select_exp(query: t.Union[exp.Expression, str], dialect: t.Optional[str] = None) -> exp.Select:
    """
    Parses or converts a variety of inputs into a SQLGlot SELECT expression.

    Args:
        query: The input to parse, which can be a SQL string or a SQLGlot expression.
        dialect: The preferred SQL dialect to use for parsing. If parsing with this
                 dialect fails, a fallback attempt is made without it.

    Returns:
        A `sqlglot.exp.Select` object.

    Raises:
        TypeError: If the input expression is not a `Select` or `Table`, or if the
                   input is not a string or Expression.
        ValueError: If the input string cannot be parsed into a `Select` or `Table`
                    expression, even after the fallback attempt.
    """
    parsed_expression: t.Optional[exp.Expression] = None
    if isinstance(query, str):
        if dialect:
            try:
                parsed_expression = parse_one(query, dialect=dialect)
            except (ParseError, TokenError, ValueError):
                pass  # Fall through to the generic parser

        if parsed_expression is None:
            try:
                parsed_expression = parse_one(query)
            except (ParseError, TokenError) as e:
                raise ValueError(f"Failed to parse the provided SQL string: '{query}'") from e
        
        query = parsed_expression

    if isinstance(query, exp.Select):
        return query
    
    if isinstance(query, exp.Table):
        return exp.select("*").from_(query)

    if isinstance(query, exp.Expression):
        raise TypeError(
            f"Cannot convert expression of type '{type(query).__name__}' to a SELECT statement. "
            "Only Select and Table expressions are supported."
        )
    else:
        raise TypeError(
            f"Unsupported input type: '{type(query).__name__}'. "
            "Input must be a SQL string or a SQLGlot Expression."
        )

def _is_parenthesized_relation_wrapper(node: exp.Expression) -> bool:
    return isinstance(node, exp.Paren) or (
        isinstance(node, exp.Subquery)
        and not isinstance(node.this, (exp.Select, exp.SetOperation, exp.Values))
    )


def _effective_table_alias(table_exp: exp.Table) -> t.Optional[exp.TableAlias]:
    alias_exp = table_exp.args.get("alias")
    if isinstance(alias_exp, exp.TableAlias):
        return alias_exp
    curr: exp.Expression = table_exp
    while (
        curr.parent is not None
        and curr.arg_key == "this"
        and _is_parenthesized_relation_wrapper(curr.parent)
        and not curr.args.get("joins")
    ):
        parent_alias = curr.parent.args.get("alias")
        if isinstance(parent_alias, exp.TableAlias):
            return parent_alias
        if curr.parent.args.get("joins"):
            break
        curr = curr.parent
    return None


def _effective_alias_name(table_exp: exp.Table) -> str:
    alias_exp = _effective_table_alias(table_exp)
    return alias_exp.name if (alias_exp is not None and alias_exp.name) else ""


def _find_dml_aliased_physical_table(table_exp: exp.Table) -> t.Optional[exp.Expression]:
    """Resolves a DML alias target (e.g. T-SQL `UPDATE u ... FROM users u` or MySQL `DELETE FROM u USING users u`)
    to the matching physical `exp.Table` (or aliased `exp.Subquery`) in the same DML scope.
    """
    parent = table_exp.parent
    if table_exp.alias:
        return None

    dml_parent: t.Optional[exp.Expression] = None
    roots: t.List[exp.Expression] = []
    if isinstance(parent, exp.Update) and table_exp.arg_key == "this":
        dml_parent = parent
        from_clause = parent.args.get("from_") or parent.args.get("from")
        if from_clause is not None:
            roots.append(from_clause)
        roots.extend(parent.args.get("joins") or ())
    elif isinstance(parent, exp.Delete) and table_exp.arg_key == "tables":
        dml_parent = parent
        if parent.this is not None:
            roots.append(parent.this)
        roots.extend(parent.args.get("using") or ())
        roots.extend(parent.args.get("joins") or ())
    elif (
        isinstance(parent, exp.Delete)
        and table_exp.arg_key == "this"
    ) or (
        isinstance(parent, exp.Join)
        and isinstance(parent.parent, exp.Table)
        and parent.parent.arg_key == "this"
        and isinstance(parent.parent.parent, exp.Delete)
    ):
        dml_parent = parent if isinstance(parent, exp.Delete) else parent.parent.parent
        using_clauses = dml_parent.args.get("using") or ()
        if not using_clauses:
            return None
        roots.extend(using_clauses)
        roots.extend(dml_parent.args.get("joins") or ())
    else:
        return None

    if not roots:
        return None

    target_name = table_exp.name.lower()
    target_db = (table_exp.db or "").lower()
    target_cat = (table_exp.catalog or "").lower()
    is_delete = isinstance(dml_parent, exp.Delete)
    leaf_matches: t.List[exp.Table] = []
    for root in roots:
        for rel in root.find_all(exp.Table):
            if rel.find_ancestor(exp.Select, exp.Update, exp.Delete) is not dml_parent:
                continue
            rel_alias = _effective_alias_name(rel)
            if not target_db and not target_cat and rel_alias.lower() == target_name:
                return rel
            if (
                not rel_alias
                and rel.name.lower() == target_name
                and (rel.db or "").lower() == target_db
                and (rel.catalog or "").lower() == target_cat
            ):
                return rel
            if is_delete and not target_db and not target_cat and not rel_alias and rel.name.lower() == target_name:
                leaf_matches.append(rel)
    if len(leaf_matches) == 1:
        return leaf_matches[0]
    if not target_db and not target_cat:
        for root in roots:
            for subq in root.find_all(exp.Subquery):
                if subq.find_ancestor(exp.Select, exp.Update, exp.Delete) is not dml_parent:
                    continue
                if subq.alias and subq.alias.lower() == target_name:
                    return subq
    return None


def extract_main_table(query: t.Union[exp.Expression, str],
                       dialect: DialectType = None,
                       quoted: t.Optional[bool] = None,
                       ) -> str:
    """
    Tries to extract the primary source table from a SQL statement (Query, DML, DDL).

    This function robustly finds the first-encountered base table by tracing through
    constructs like CTEs, subqueries, joins, and unions.

    Returns:
        The normalized SQL string representation of the table's name.
    """
    if not isinstance(query, exp.Expression):
        if dialect and Dialect.get(dialect):
            query_exp = parse_one(query, dialect=dialect)
        else:
            query_exp = parse_one(query)
    else:
        query_exp = query.copy()

    saw_table_function = False

    def _resolve_table(
        node: exp.Expression,
        visited: t.Optional[t.Set[int]] = None,
        resolve_ctes: bool = True,
    ) -> t.Optional[t.Union[exp.Table, exp.Identifier]]:
        nonlocal saw_table_function
        if visited is None:
            visited = set()

        if node is None:
            return None
            
        node_id = id(node)
        if node_id in visited:
            return None  # Prevent infinite loops on recursive CTEs
        visited.add(node_id)
        
        if isinstance(node, exp.Table):
            if not node.name:
                saw_table_function = True
                for join in (node.args.get("joins") or ()):
                    resolved = _resolve_table(join.this, visited, resolve_ctes=True)
                    if resolved is not None:
                        return resolved
                return None
            if resolve_ctes and not node.db and not node.catalog:
                cte = visible_cte_map(node).get(node.name.lower())
                if cte is not None:
                    return _resolve_table(cte.this, visited, resolve_ctes=True)
            return node
        elif isinstance(node, exp.Identifier):
            if resolve_ctes:
                cte = visible_cte_map(node).get(node.name.lower())
                if cte is not None:
                    return _resolve_table(cte.this, visited, resolve_ctes=True)
            return node
        elif isinstance(node, exp.Create):
            return _resolve_table(
                t.cast("exp.Expression", node.this).find(exp.Table),
                visited,
                resolve_ctes=False,
            )
        elif isinstance(node, exp.Delete):
            target_tables = [tbl for tbl in (node.args.get("tables") or ()) if isinstance(tbl, exp.Table)]
            target_node = target_tables[0] if target_tables else node.this
            if isinstance(target_node, exp.Table):
                physical_target = _find_dml_aliased_physical_table(target_node)
                if physical_target is not None:
                    return _resolve_table(physical_target, visited, resolve_ctes=True)
            return _resolve_table(target_node, visited, resolve_ctes=False)
        elif isinstance(node, exp.Update):
            if isinstance(node.this, exp.Table):
                physical_target = _find_dml_aliased_physical_table(node.this)
                if physical_target is not None:
                    return _resolve_table(physical_target, visited, resolve_ctes=True)
            return _resolve_table(node.this, visited, resolve_ctes=False)
        elif isinstance(node, (exp.Drop, exp.Insert, exp.Merge)):
            return _resolve_table(node.this, visited, resolve_ctes=False)
        elif isinstance(node, exp.Subquery):
            resolved = _resolve_table(node.this, visited, resolve_ctes=resolve_ctes)
            if resolved is not None:
                return resolved
            for join in (node.args.get("joins") or ()):
                resolved = _resolve_table(join.this, visited, resolve_ctes=resolve_ctes)
                if resolved is not None:
                    return resolved
            return None
        elif isinstance(node, (exp.Describe, exp.Schema, exp.Lateral, exp.Final)):
            return _resolve_table(node.this, visited, resolve_ctes=resolve_ctes)
        elif isinstance(node, exp.TruncateTable):
            return _resolve_table(node.find(exp.Table), visited, resolve_ctes=False)
        elif isinstance(node, exp.Select):
            from_exp = t.cast("t.Optional[exp.From]", node.args.get("from_") or node.args.get("from"))
            if from_exp:
                resolved = _resolve_table(from_exp.this, visited, resolve_ctes=True)
                if resolved is not None:
                    return resolved
            for join in (node.args.get("joins") or ()):
                resolved = _resolve_table(join.this, visited, resolve_ctes=True)
                if resolved is not None:
                    return resolved
        elif isinstance(node, exp.SetOperation):
            # Take the main table from the first statement in UNION / INTERSECT / EXCEPT,
            # falling back to subsequent branches if the first has no physical table.
            return (
                _resolve_table(node.this, visited, resolve_ctes=True)
                or _resolve_table(node.expression, visited, resolve_ctes=True)
            )
            
        return None

    # Start resolving from the top level
    table_name = _resolve_table(query_exp)

    # Fallback: search for a physical table in relation positions only (skip WHERE/SELECT/ON subqueries)
    def _iter_relation_tables(node: t.Optional[exp.Expression]) -> t.Iterator[exp.Table]:
        if node is None:
            return
        if isinstance(node, exp.SetOperation):
            yield from _iter_relation_tables(node.this)
            yield from _iter_relation_tables(node.expression)
        elif isinstance(node, exp.Select):
            from_clause = node.args.get("from_") or node.args.get("from")
            if from_clause is not None:
                yield from _iter_relation_tables(from_clause.this)
            for join in (node.args.get("joins") or ()):
                yield from _iter_relation_tables(join.this)
        elif isinstance(node, (exp.From, exp.Join, exp.Lateral, exp.Paren, exp.Subquery, exp.Final)):
            yield from _iter_relation_tables(node.this)
            for join in (node.args.get("joins") or ()):
                yield from _iter_relation_tables(join.this)
        elif isinstance(node, exp.Table):
            yield node
            for join in (node.args.get("joins") or ()):
                yield from _iter_relation_tables(join.this)

    if not table_name:
        if isinstance(query_exp, (exp.Select, exp.SetOperation, exp.Subquery, exp.Paren, exp.Final)):
            candidates: t.Iterable[exp.Table] = _iter_relation_tables(query_exp)
        else:
            candidates = query_exp.find_all(exp.Table)
        for candidate in candidates:
            resolved = _resolve_table(candidate)
            if isinstance(resolved, exp.Table) and resolved.name:
                table_name = resolved
                break
            if table_name is None and not candidate.name:
                table_name = candidate

    if not isinstance(table_name, (exp.Identifier, exp.Table)):
        if saw_table_function:
            raise ValueError(f"Query uses a table-generating function; no physical table found: {str(query)[:100]}...")
        raise ValueError(f"Could not extract a main table from the query: {str(query)[:100]}...")
    
    if isinstance(table_name, exp.Table):
        if table_name.name:
            # Only keep the identifiers (preserving 4-part Dot nodes and empty db in `mydb..users`)
            table_name = exp.Table(
                this=table_name.this.copy() if isinstance(table_name.this, exp.Expression) else table_name.this,
                db=table_name.args["db"].copy() if isinstance(table_name.args.get("db"), exp.Expression) else table_name.args.get("db"),
                catalog=table_name.args["catalog"].copy() if isinstance(table_name.args.get("catalog"), exp.Expression) else table_name.args.get("catalog"),
            )
        else:
            raise ValueError(f"Query uses a table-generating function; no physical table found: {str(query)[:100]}...")
    if quoted is not None:
        for identifier_exp in table_name.find_all(exp.Identifier):
            if identifier_exp.this:
                identifier_exp.set("quoted", quoted)

    if dialect and Dialect.get(dialect):
        return table_name.sql(dialect=dialect)
    else:
        return table_name.sql()

def dialect_insensitive_tbl_name(table_name: TableName, from_dialect: str) -> str:
    """
    Normalizes a table name by parsing it with a given dialect and then
    rendering it back to a standard SQL string. This removes any dialect-specific
    quoting or casing.
    
    Args:
        table_name: The table name string to normalize.
        from_dialect: The SQL dialect of the input table name.

    Returns:
        A normalized string representation of the table name.
    """
    if not table_name:
        return table_name
        
    if isinstance(table_name, exp.Expression):
        return table_name.sql()

    try:
        table_exp: exp.Table = parse_one(str(table_name), read=from_dialect, into=exp.Table)
        return table_exp.sql()
    except (ValueError, ParseError, TokenError):
        return str(table_name)
    
def identifier_requires_quoting(name: str, dialect_name: str, identify_setting: t.Union[str, bool] = "safe") -> bool:
    """
    Determines if a given name string would be quoted for a given dialect.

    Args:
        name: The string name to check.
        dialect_name: The name of the dialect (e.g., "kafka", "postgres", "bigquery").
        identify_setting: The 'identify' setting passed to the Generator.
                          Can be False, True, 'always', or 'safe'.

    Returns:
        True if the name would be quoted, False otherwise.
    """
    # 1. Instantiate the dialect and a generator with the desired settings.
    dialect = Dialect.get_or_raise(dialect_name)
    identify_arg = True if identify_setting == "always" else identify_setting
    generator = dialect.generator(identify=identify_arg)

    # 2. Create a dummy Identifier expression without forcing quoted=False so
    #    identifiers containing spaces/special chars are properly quoted.
    identifier_node = exp.to_identifier(name)

    # 3. Generate the SQL for this identifier. This invokes the full logic of
    #    the dialect's `generator_class.identifier_sql` method.
    rendered_string = generator.sql(identifier_node)

    # 4. Check if the output is actually quoted.
    is_quoted = rendered_string.startswith(dialect.IDENTIFIER_START) and \
                rendered_string.endswith(dialect.IDENTIFIER_END)

    if not is_quoted:
        return False

    # 5. As a final sanity check (restoring your good point), ensure the content
    #    inside the quotes is the original name. This prevents edge cases where a
    #    name might coincidentally start/end with quote characters.
    unquoted_content = rendered_string[len(dialect.IDENTIFIER_START):-len(dialect.IDENTIFIER_END)]
    
    # The generator might escape the closing identifier char (e.g., "" for "), so we unescape it.
    escaped_end = getattr(generator, "_escaped_identifier_end", dialect.IDENTIFIER_END * 2)
    original_end = dialect.IDENTIFIER_END
    unquoted_content = unquoted_content.replace(escaped_end, original_end)

    return unquoted_content == name

def split_and_conditions(condition_expr: t.Optional[exp.Expression]) -> t.List[exp.Expression]:
    """Iteratively extract individual conditions connected by AND in O(K) time."""
    if not condition_expr:
        return []
    result: t.List[exp.Expression] = []
    stack: t.List[exp.Expression] = [condition_expr]
    while stack:
        curr = stack.pop()
        if isinstance(curr, exp.And):
            stack.append(curr.right)
            stack.append(curr.left)
        elif isinstance(curr, exp.Paren):
            stack.append(curr.this)
        else:
            result.append(curr)
    return result


def visible_cte_map(node: exp.Expression) -> t.Dict[str, exp.CTE]:
    """Returns mapping of lowercase lexically visible CTE alias -> exp.CTE (innermost scope wins)."""
    visible: t.Dict[str, exp.CTE] = {}
    enclosing_cte_for_with: t.Dict[int, exp.CTE] = {}
    curr = node.parent
    while curr is not None:
        if isinstance(curr, exp.CTE) and isinstance(curr.parent, exp.With):
            enclosing_cte_for_with[id(curr.parent)] = curr
        with_exp = curr.args.get("with_")
        if isinstance(with_exp, exp.With):
            enclosing = enclosing_cte_for_with.get(id(with_exp))
            if enclosing is None:
                for cte in with_exp.expressions:
                    if cte.alias:
                        visible.setdefault(cte.alias.lower(), cte)
            else:
                is_recursive = bool(with_exp.args.get("recursive"))
                for cte in with_exp.expressions:
                    if cte is enclosing:
                        if is_recursive and cte.alias:
                            visible.setdefault(cte.alias.lower(), cte)
                        break
                    if cte.alias:
                        visible.setdefault(cte.alias.lower(), cte)
        curr = curr.parent
    return visible


@dataclass
class ExtractedTablePushdown:
    """Structured representation of a table and its pushdown conditions."""
    table_name: str
    table_node: exp.Table
    alias: str
    condition_sql: t.Optional[str] = None
    condition_node: t.Optional[exp.Expression] = None
    _conditions: t.List[exp.Expression] = field(default_factory=list, repr=False)

class TablePushdownExtractor:
    def __init__(self, parsed_ast: exp.Expression):
        """
        Pre-computes and indexes all tables by their local query scope in a single pass.
        """
        self.parsed = parsed_ast
        self.scope_types = (exp.Select, exp.Update, exp.Delete)
        self.tables_by_scope: t.Dict[t.Any, t.List[exp.Table]] = defaultdict(list)
        self.relation_count_by_scope: t.Dict[t.Any, int] = defaultdict(int)
        self.non_physical_aliases_by_scope: t.Dict[t.Any, t.Set[str]] = defaultdict(set)
        self.array_join_columns_by_scope: t.Dict[t.Any, t.Set[t.Tuple[t.Optional[int], t.Tuple[str, ...]]]] = defaultdict(set)
        self.tables_data: t.List[ExtractedTablePushdown] = []
        self.node_to_data: t.Dict[int, ExtractedTablePushdown] = {}
        self.cte_aliases = {cte.alias.lower() for cte in parsed_ast.find_all(exp.CTE) if cte.alias}

        # Find all tables and group them by their immediate parent scope
        for table_exp in parsed_ast.find_all(exp.Table):
            if self._is_dml_alias_target(table_exp):
                continue
            scope = table_exp.find_ancestor(*self.scope_types)
            scope_id = id(scope) if scope else 'root'

            if not table_exp.name:
                if self._is_relation_position(table_exp):
                    self.relation_count_by_scope[scope_id] += 1
                    self._record_non_physical_aliases(scope_id, table_exp)
                continue

            if (
                not self._is_dml_target(table_exp)
                and not table_exp.db
                and not table_exp.catalog
            ):
                cte_node = visible_cte_map(table_exp).get(table_exp.name.lower())
                if cte_node is not None:
                    if self._is_relation_position(table_exp):
                        self.relation_count_by_scope[scope_id] += 1
                        self.non_physical_aliases_by_scope[scope_id].add(
                            (self._effective_alias_name(table_exp) or table_exp.name).lower()
                        )
                        self._record_non_physical_aliases(scope_id, table_exp)
                        eff_alias = self._effective_table_alias(table_exp)
                        if not (eff_alias is not None and eff_alias.columns):
                            cte_alias_exp = cte_node.args.get("alias")
                            if isinstance(cte_alias_exp, exp.TableAlias):
                                for col_alias in (cte_alias_exp.columns or ()):
                                    if col_alias.name:
                                        self.non_physical_aliases_by_scope[scope_id].add(col_alias.name.lower())
                    continue

            self.tables_by_scope[scope_id].append(table_exp)
            self.relation_count_by_scope[scope_id] += 1

            data = ExtractedTablePushdown(
                table_node=table_exp,
                table_name=table_exp.name,
                alias=self._effective_alias_name(table_exp) or table_exp.name
            )
            self.tables_data.append(data)
            self.node_to_data[id(table_exp)] = data

        # Track non-physical FROM/JOIN/USING relations (subqueries, VALUES, UNNEST, TABLE(FLATTEN(...))) per scope
        unnest_cls = getattr(exp, "Unnest", None)
        table_from_rows_cls = getattr(exp, "TableFromRows", None)
        non_physical_types = tuple(
            cls for cls in (exp.Subquery, exp.Values, unnest_cls, table_from_rows_cls) if cls is not None
        )
        for rel_exp in parsed_ast.find_all(*non_physical_types):
            if self._is_relation_position(rel_exp):
                scope = rel_exp.find_ancestor(*self.scope_types)
                scope_id = id(scope) if scope else 'root'
                self.relation_count_by_scope[scope_id] += 1
                self._record_non_physical_aliases(scope_id, rel_exp)

        # Track ClickHouse ARRAY JOIN synthetic columns/aliases
        array_joins = [
            join_exp
            for join_exp in parsed_ast.find_all(exp.Join)
            if (join_exp.args.get("kind") or "").upper() == "ARRAY"
        ]
        array_join_scopes: t.List[t.Any] = []
        for join_exp in array_joins:
            scope = join_exp.find_ancestor(*self.scope_types)
            scope_id = id(scope) if scope else 'root'
            array_join_scopes.append(scope_id)
            for item in (join_exp.this, *(join_exp.args.get("expressions") or ())):
                if isinstance(item, exp.Alias) and item.alias:
                    alias_lower = item.alias.lower()
                    self.non_physical_aliases_by_scope[scope_id].add(alias_lower)
                    self.array_join_columns_by_scope[scope_id].add((None, (alias_lower,)))
                else:
                    base_col, dot_parts = self._unwrap_dot_column(item)
                    if base_col is not None and (dot_parts or base_col.name):
                        leaf_lower = dot_parts[-1] if dot_parts else base_col.name.lower()
                        self.non_physical_aliases_by_scope[scope_id].add(leaf_lower)
                        item_tbl, item_strip = self._resolve_column_target(base_col)
                        if item_tbl is not None:
                            self.array_join_columns_by_scope[scope_id].add(
                                (id(item_tbl), self._stripped_column_path(base_col, item_strip) + dot_parts)
                            )
                        else:
                            self.array_join_columns_by_scope[scope_id].add((None, (leaf_lower,)))
                            full_path = tuple(
                                p.lower() for p in (base_col.catalog, base_col.db, base_col.table, base_col.name) if p
                            ) + dot_parts
                            if len(full_path) > 1:
                                self.array_join_columns_by_scope[scope_id].add((None, full_path))
        for scope_id in array_join_scopes:
            self.relation_count_by_scope[scope_id] += 1

        # Track LATERAL relations (FROM/JOIN lateral subqueries & UNNEST, or Spark LATERAL VIEW)
        for lat_exp in parsed_ast.find_all(exp.Lateral):
            if isinstance(lat_exp.parent, (exp.From, exp.Join, exp.Select, exp.Table, exp.Subquery)):
                scope = lat_exp.find_ancestor(*self.scope_types)
                scope_id = id(scope) if scope else 'root'
                self.relation_count_by_scope[scope_id] += 1
                self._record_non_physical_aliases(scope_id, lat_exp)
                if isinstance(lat_exp.this, exp.Expression):
                    self._record_non_physical_aliases(scope_id, lat_exp.this)

    @staticmethod
    def _unwrap_dot_column(node: exp.Expression) -> t.Tuple[t.Optional[exp.Column], t.Tuple[str, ...]]:
        if isinstance(node, exp.Column):
            return node, ()
        if not isinstance(node, exp.Dot):
            return None, ()
        parts: t.List[str] = []
        curr: exp.Expression = node
        while isinstance(curr, exp.Dot):
            if isinstance(curr.expression, exp.Identifier) and curr.expression.name:
                parts.append(curr.expression.name.lower())
            else:
                return None, ()
            curr = curr.this
        if isinstance(curr, exp.Column):
            parts.reverse()
            return curr, tuple(parts)
        return None, ()

    @staticmethod
    def _trailing_dot_parts(col: exp.Column) -> t.Tuple[str, ...]:
        parts: t.List[str] = []
        curr: exp.Expression = col
        while isinstance(curr.parent, exp.Dot) and curr.arg_key == "this":
            dot_expr = curr.parent.expression
            if isinstance(dot_expr, exp.Identifier) and dot_expr.name:
                parts.append(dot_expr.name.lower())
            else:
                break
            curr = curr.parent
        return tuple(parts)

    @staticmethod
    def _table_parts(table_exp: exp.Table) -> t.Tuple[str, ...]:
        parts: t.List[str] = []
        cat_exp = table_exp.args.get("catalog")
        db_exp = table_exp.args.get("db")
        if cat_exp is not None:
            parts.append((table_exp.catalog or "").lower())
        if db_exp is not None or cat_exp is not None:
            parts.append((table_exp.db or "").lower())
        this_exp = table_exp.this
        if isinstance(this_exp, exp.Dot):
            dot_parts: t.List[str] = []
            curr: exp.Expression = this_exp
            while isinstance(curr, exp.Dot):
                dot_parts.append((curr.expression.name or "").lower())
                curr = curr.this
            dot_parts.append((curr.name or "").lower())
            dot_parts.reverse()
            parts.extend(dot_parts)
        elif table_exp.name:
            parts.append(table_exp.name.lower())
        return tuple(parts)

    @staticmethod
    def _join_semantics(join_node: exp.Join) -> t.Tuple[str, str, bool, bool, bool]:
        side = (join_node.args.get("side") or "INNER").upper()
        kind = (join_node.args.get("kind") or "").upper()
        method = (join_node.args.get("method") or "").upper()
        is_asof = kind == "ASOF" or side == "ASOF" or method == "ASOF"
        is_any = kind == "ANY" or side == "ANY"
        is_positional = TablePushdownExtractor._is_positional_join(join_node)
        return side, kind, is_asof, is_any, is_positional

    @staticmethod
    def _stripped_column_path(col: exp.Column, strip_mode: str) -> t.Tuple[str, ...]:
        if strip_mode == "dot_table":
            return ()
        if strip_mode == "full":
            parts = (col.name,)
        elif strip_mode == "cat_db":
            parts = (col.table, col.name)
        elif strip_mode == "cat":
            parts = (col.db, col.table, col.name)
        elif strip_mode == "db":
            parts = (col.table, col.name)
        else:
            parts = (col.catalog, col.db, col.table, col.name)
        return tuple(p.lower() for p in parts if p)

    def _record_non_physical_aliases(self, scope_id: t.Any, node: exp.Expression) -> None:
        tvf_types = tuple(
            cls
            for cls in (
                getattr(exp, "JSONTable", None),
                getattr(exp, "XMLTable", None),
                getattr(exp, "OpenJSON", None),
            )
            if cls is not None
        )
        tvf_col_def_types = tuple(
            cls
            for cls in (
                getattr(exp, "ColumnDef", None),
                getattr(exp, "JSONColumnDef", None),
                getattr(exp, "OpenJSONColumnDef", None),
            )
            if cls is not None
        )
        curr: t.Optional[exp.Expression] = node
        while curr is not None:
            if curr.alias:
                self.non_physical_aliases_by_scope[scope_id].add(curr.alias.lower())
            alias_exp = curr.args.get("alias")
            if isinstance(alias_exp, exp.TableAlias):
                for col_alias in (alias_exp.columns or ()):
                    if col_alias.name:
                        self.non_physical_aliases_by_scope[scope_id].add(col_alias.name.lower())
            tvf_node = (
                curr
                if (tvf_types and isinstance(curr, tvf_types))
                else (curr.this if (tvf_types and isinstance(curr.this, tvf_types)) else None)
            )
            if tvf_node is not None and tvf_col_def_types:
                for col_def in tvf_node.find_all(*tvf_col_def_types):
                    if isinstance(col_def.this, exp.Identifier) and col_def.this.name:
                        self.non_physical_aliases_by_scope[scope_id].add(col_def.this.name.lower())
            offset = curr.args.get("offset")
            if isinstance(offset, exp.Identifier) and offset.name:
                self.non_physical_aliases_by_scope[scope_id].add(offset.name.lower())
            elif isinstance(offset, exp.Expression) and offset.alias_or_name:
                self.non_physical_aliases_by_scope[scope_id].add(offset.alias_or_name.lower())
            if (
                curr.parent is not None
                and curr.arg_key == "this"
                and self._is_parenthesized_relation_wrapper(curr.parent)
                and not curr.args.get("joins")
                and not curr.parent.args.get("joins")
            ):
                curr = curr.parent
            else:
                break

    @staticmethod
    def _is_dml_target(table_exp: exp.Table) -> bool:
        if table_exp.arg_key != "this":
            return False
        parent = table_exp.parent
        if isinstance(parent, exp.Delete):
            return not bool(parent.args.get("tables"))
        if isinstance(parent, (exp.Update, exp.Insert, exp.Merge)):
            return True
        return (
            isinstance(parent, exp.Schema)
            and parent.arg_key == "this"
            and isinstance(parent.parent, exp.Insert)
        )

    @staticmethod
    def _is_dml_alias_target(table_exp: exp.Table) -> bool:
        parent = table_exp.parent
        if isinstance(parent, exp.Delete) and table_exp.arg_key == "tables":
            return parent.this is not None or bool(parent.args.get("using"))
        return _find_dml_aliased_physical_table(table_exp) is not None

    @staticmethod
    def _is_parenthesized_relation_wrapper(node: exp.Expression) -> bool:
        return _is_parenthesized_relation_wrapper(node)

    @classmethod
    def _effective_table_alias(cls, table_exp: exp.Table) -> t.Optional[exp.TableAlias]:
        return _effective_table_alias(table_exp)

    @classmethod
    def _effective_alias_name(cls, table_exp: exp.Table) -> str:
        return _effective_alias_name(table_exp)

    @staticmethod
    def _is_positional_join(join_node: exp.Join) -> bool:
        return (
            (join_node.args.get("method") or "").upper() == "POSITIONAL"
            or (join_node.args.get("kind") or "").upper() == "POSITIONAL"
        )

    @staticmethod
    def _has_table_modifier_in_scope(tbl: exp.Table, scope_node: exp.Expression) -> bool:
        curr: t.Optional[exp.Expression] = tbl
        while curr is not None and curr is not scope_node:
            if (
                isinstance(curr, exp.Final)
                or curr.args.get("pivots")
                or curr.args.get("sample")
                or curr.args.get("match")
            ):
                return True
            curr = curr.parent
        return False

    @staticmethod
    def _is_relation_position(node: exp.Expression) -> bool:
        if TablePushdownExtractor._is_parenthesized_relation_wrapper(node):
            return False
        curr = node
        while (
            curr.parent is not None
            and curr.arg_key == "this"
            and TablePushdownExtractor._is_parenthesized_relation_wrapper(curr.parent)
        ):
            curr = curr.parent
        parent = curr.parent
        if isinstance(parent, (exp.From, exp.Join)):
            return True
        if isinstance(parent, exp.Delete) and (
            curr.arg_key in ("using", "tables")
            or (curr.arg_key == "this" and bool(parent.args.get("tables")))
        ):
            return True
        if isinstance(parent, exp.Update) and curr.arg_key in ("from_", "this"):
            return True
        return False

    def _collect_scope_table_ids(
        self,
        node: t.Optional[exp.Expression],
        scope_node: exp.Expression,
    ) -> t.Set[int]:
        if node is None:
            return set()
        return {
            id(tbl)
            for tbl in node.find_all(exp.Table)
            if id(tbl) in self.node_to_data and tbl.find_ancestor(*self.scope_types) is scope_node
        }

    def _analyze_relation_nullability(
        self,
        node: t.Optional[exp.Expression],
        scope_node: exp.Expression,
        null_producing_ids: t.Set[int],
    ) -> t.Set[int]:
        if node is None or isinstance(node, self.scope_types):
            return set()
        if isinstance(node, exp.Table):
            active = (
                {id(node)}
                if (id(node) in self.node_to_data and node.find_ancestor(*self.scope_types) is scope_node)
                else set()
            )
        elif isinstance(node, (exp.Subquery, exp.Paren)):
            active = self._analyze_relation_nullability(node.this, scope_node, null_producing_ids)
        else:
            active = self._collect_scope_table_ids(node, scope_node)

        for nested_join in (node.args.get("joins") or ()):
            self._update_outer_join_nullability(nested_join, scope_node, active, null_producing_ids)
        return active

    def _update_outer_join_nullability(
        self,
        join_node: exp.Join,
        scope_node: exp.Expression,
        active_table_ids: t.Set[int],
        null_producing_ids: t.Set[int],
    ) -> None:
        side, kind, is_asof, is_any, is_positional = self._join_semantics(join_node)
        right_ids = self._analyze_relation_nullability(
            join_node.this, scope_node, null_producing_ids
        )
        if side == "LEFT":
            null_producing_ids.update(right_ids)
        elif side == "RIGHT":
            null_producing_ids.update(active_table_ids)
        elif side == "FULL" or is_positional:
            null_producing_ids.update(active_table_ids)
            null_producing_ids.update(right_ids)
        if is_asof or (is_any and side != "RIGHT") or (kind in ("ANTI", "SEMI") and side != "RIGHT"):
            null_producing_ids.update(right_ids)
        active_table_ids.update(right_ids)

    def _resolve_qualified_in_scope(
        self,
        tables_in_scope: t.Sequence[exp.Table],
        col_table_lower: str,
        col_db_lower: str,
        col_cat_lower: str,
    ) -> t.Tuple[t.Optional[exp.Table], bool]:
        qual_parts = (
            (col_cat_lower, col_db_lower, col_table_lower)
            if col_cat_lower
            else (col_db_lower, col_table_lower)
        )
        matches = []
        for table_exp in tables_in_scope:
            if self._effective_alias_name(table_exp):
                continue
            t_parts = self._table_parts(table_exp)
            if len(t_parts) >= len(qual_parts) and t_parts[-len(qual_parts):] == qual_parts:
                matches.append(table_exp)
        if not matches:
            return None, False
        if len(matches) == 1:
            return matches[0], False
        # Distinct full qualifiers disambiguate identically named trailing parts
        distinct = {self._table_parts(t) for t in matches}
        if len(distinct) == 1:
            return matches[0], False
        return None, True

    def _outer_enclosing_scope(self, scope: t.Optional[exp.Expression]) -> t.Optional[exp.Expression]:
        if scope is None:
            return None
        curr = scope.parent
        while curr is not None:
            if isinstance(curr, exp.CTE):
                return None
            if isinstance(curr, exp.Subquery) and self._is_relation_position(curr):
                return None
            if isinstance(curr, exp.Lateral):
                curr = curr.parent
                continue
            if isinstance(curr, self.scope_types):
                return curr
            curr = curr.parent
        return None

    def _has_visible_enclosing_relation(self, scope: t.Optional[exp.Expression]) -> bool:
        curr = self._outer_enclosing_scope(scope)
        while curr is not None:
            if self.relation_count_by_scope.get(id(curr), 0) > 0 or self.tables_by_scope.get(id(curr)):
                return True
            curr = self._outer_enclosing_scope(curr)
        return False

    def get_table_for_column(self, column: exp.Column) -> t.Optional[exp.Table]:
        """Resolves the table for a column using the pre-computed scope index."""
        if not isinstance(column, exp.Column):
            return None

        col_table_lower = column.table.lower() if column.table else ""
        col_db_lower = column.db.lower() if column.db else ""
        col_cat_lower = column.catalog.lower() if column.catalog else ""
        current_scope = column.find_ancestor(*self.scope_types)

        # Traverse scopes from innermost to outermost
        while True:
            scope_id = id(current_scope) if current_scope else 'root'
            tables_in_scope = self.tables_by_scope.get(scope_id, [])

            if col_table_lower:
                if col_db_lower or col_cat_lower:
                    # Qualified with db/catalog (e.g., db.tbl.col or cat.db.tbl.col): never match an alias or wrong db
                    matched, is_ambiguous = self._resolve_qualified_in_scope(
                        tables_in_scope, col_table_lower, col_db_lower, col_cat_lower
                    )
                    if is_ambiguous:
                        return None
                    if matched is not None:
                        return matched
                else:
                    # CASE 1: Single-qualifier Column (e.g., t.amount or tbl.amount)
                    alias_matches = [
                        table_exp
                        for table_exp in tables_in_scope
                        if col_table_lower == self._effective_alias_name(table_exp).lower()
                    ]
                    if len(alias_matches) == 1:
                        return alias_matches[0]
                    if len(alias_matches) > 1:
                        return None

                    if col_table_lower in self.non_physical_aliases_by_scope.get(scope_id, ()):
                        return None

                    found_results = {
                        (
                            self._table_parts(table_exp),
                            (self._effective_alias_name(table_exp) or table_exp.name).lower(),
                        )
                        for table_exp in tables_in_scope
                        if col_table_lower == (self._effective_alias_name(table_exp) or table_exp.name).lower()
                    }
                    if len(found_results) > 1:
                        return None
                    if len(found_results) == 1:
                        target_key = next(iter(found_results))
                        for table_exp in tables_in_scope:
                            if (
                                self._table_parts(table_exp),
                                (self._effective_alias_name(table_exp) or table_exp.name).lower(),
                            ) == target_key:
                                return table_exp
            else:
                # CASE 2: Unqualified Column (e.g., amount)
                rel_count = self.relation_count_by_scope.get(scope_id, 0)
                if len(tables_in_scope) == 1 and rel_count == 1:
                    if self._has_visible_enclosing_relation(current_scope):
                        return None
                    return tables_in_scope[0]
                if len(tables_in_scope) > 1 or rel_count >= 1:
                    # Ambiguous across multiple relations or belongs to a non-physical relation in this scope
                    return None

            # Try Outer Scope (Correlated subqueries)
            current_scope = self._outer_enclosing_scope(current_scope)
            if current_scope is None:
                break

        return None

    def _has_enclosing_non_physical_alias(self, start_scope: t.Optional[exp.Expression], alias_lower: str) -> bool:
        curr = start_scope
        while curr is not None:
            sc_id = id(curr)
            if alias_lower in self.non_physical_aliases_by_scope.get(sc_id, ()):
                return True
            curr = self._outer_enclosing_scope(curr)
        return False

    def _resolve_column_target(self, column: exp.Column) -> t.Tuple[t.Optional[exp.Table], str]:
        """Resolves a column (including nested struct references like `meta.k`, `t.meta.k`, `db.tbl.meta.k`)
        to its physical `exp.Table` and the qualifier strip mode (`full`, `cat_db`, `cat`, `db`, `none`).
        """
        tbl = self.get_table_for_column(column)
        if tbl is not None:
            return tbl, "full"
        if not column.table:
            return None, "none"

        col_table_lower = column.table.lower()
        col_db_lower = column.db.lower() if column.db else ""
        col_cat_lower = column.catalog.lower() if column.catalog else ""
        current_scope = column.find_ancestor(*self.scope_types)

        while True:
            scope_id = id(current_scope) if current_scope else 'root'
            tables_in_scope = self.tables_by_scope.get(scope_id, [])
            rel_count = self.relation_count_by_scope.get(scope_id, 0)

            if col_cat_lower and col_db_lower:
                # 4-part table qualifier wrapped in Dot: srv.cat.db1.tbl.col
                if isinstance(column.parent, exp.Dot) and column.arg_key == "this" and column.name:
                    four_parts = (col_cat_lower, col_db_lower, col_table_lower, column.name.lower())
                    four_part_matches = [
                        t for t in tables_in_scope
                        if not self._effective_alias_name(t) and self._table_parts(t) == four_parts
                    ]
                    if len(four_part_matches) == 1:
                        return four_part_matches[0], "dot_table"
                    if len(four_part_matches) > 1:
                        return None, "none"
                # 4-part: db.tbl.struct.field (cat=db, db=tbl) or 5-part cat.db.tbl.struct.field
                unaliased_db_matches = [
                    t for t in tables_in_scope
                    if (
                        not self._effective_alias_name(t)
                        and len(self._table_parts(t)) >= 2
                        and self._table_parts(t)[-2:] == (col_cat_lower, col_db_lower)
                    )
                ]
                if len(unaliased_db_matches) == 1:
                    return unaliased_db_matches[0], "cat_db"
                if len(unaliased_db_matches) > 1:
                    return None, "none"
                alias_matches = [t for t in tables_in_scope if self._effective_alias_name(t).lower() == col_cat_lower]
                if len(alias_matches) == 1:
                    return alias_matches[0], "cat"
                if len(alias_matches) > 1:
                    return None, "none"
                if col_cat_lower in self.non_physical_aliases_by_scope.get(scope_id, ()):
                    return None, "none"
                unaliased_leaf_matches = [
                    t for t in tables_in_scope if not self._effective_alias_name(t) and t.name.lower() == col_cat_lower
                ]
                if len(unaliased_leaf_matches) == 1:
                    return unaliased_leaf_matches[0], "cat"
                if len(unaliased_leaf_matches) > 1:
                    return None, "none"
            elif col_db_lower and not col_cat_lower:
                # 3-part: t.struct.field or tbl.struct.field
                alias_matches = [t for t in tables_in_scope if self._effective_alias_name(t).lower() == col_db_lower]
                if len(alias_matches) == 1:
                    return alias_matches[0], "db"
                if len(alias_matches) > 1:
                    return None, "none"
                if col_db_lower in self.non_physical_aliases_by_scope.get(scope_id, ()):
                    return None, "none"
                unaliased_matches = [t for t in tables_in_scope if not self._effective_alias_name(t) and t.name.lower() == col_db_lower]
                if len(unaliased_matches) == 1:
                    return unaliased_matches[0], "db"
                if len(unaliased_matches) > 1:
                    return None, "none"
            else:
                # 2-part: struct.field on a single unambiguous table in scope
                if len(tables_in_scope) == 1 and rel_count == 1:
                    if (
                        not self._has_enclosing_non_physical_alias(current_scope, col_table_lower)
                        and not self._has_visible_enclosing_relation(current_scope)
                    ):
                        return tables_in_scope[0], "none"
                    return None, "none"
                if len(tables_in_scope) > 0 or rel_count > 0:
                    return None, "none"

            current_scope = self._outer_enclosing_scope(current_scope)
            if current_scope is None:
                break

        return None, "none"
    
    def extract(self) -> t.List[ExtractedTablePushdown]:
        """
        Analyzes the AST to extract predicates (WHERE/JOIN conditions) that can be 
        safely "pushed down" to individual tables.

        The method performs a scoped analysis of SELECT, UPDATE, and DELETE statements 
        to identify conditions that reference exactly one table.
        """
        for data in self.tables_data:
            data._conditions.clear()

        for scope_node in self.parsed.find_all(*self.scope_types):
            scope_tables = self.tables_by_scope.get(id(scope_node), ())
            scope_table_ids = {id(tbl) for tbl in scope_tables}
            joins: t.List[exp.Join] = scope_node.args.get("joins") or []
            non_pushable_table_ids: t.Set[int] = {
                id(tbl)
                for tbl in scope_tables
                if (
                    self._has_table_modifier_in_scope(tbl, scope_node)
                    or bool((self._effective_table_alias(tbl) or exp.TableAlias()).columns)
                )
            }
            if (
                scope_node.args.get("pivots")
                or scope_node.args.get("sample")
                or scope_node.args.get("match")
                or scope_node.args.get("connect")
                or any(j.args.get("pivots") for j in joins)
            ):
                non_pushable_table_ids.update(scope_table_ids)
            array_join_cols = self.array_join_columns_by_scope.get(id(scope_node), ())
            select_aliases: t.Set[str] = set()
            if isinstance(scope_node, exp.Select):
                for proj in scope_node.expressions:
                    if isinstance(proj, exp.Alias) and proj.alias:
                        is_identity_col = (
                            isinstance(proj.this, exp.Column)
                            and proj.this.name.lower() == proj.alias.lower()
                            and (not proj.this.table or self.get_table_for_column(proj.this) is not None)
                        )
                        if not is_identity_col:
                            select_aliases.add(proj.alias.lower())
            # Track tables on the nullable side of outer joins so WHERE/later ON filters never prune unmatched NULL rows
            null_producing_ids: t.Set[int] = set(non_pushable_table_ids)
            active_table_ids: t.Set[int] = set()
            from_clause = scope_node.args.get("from_") or scope_node.args.get("from")
            if isinstance(from_clause, exp.From):
                active_table_ids.update(
                    self._analyze_relation_nullability(from_clause.this, scope_node, null_producing_ids)
                )
            if isinstance(scope_node, (exp.Update, exp.Delete)):
                active_table_ids.update(
                    self._analyze_relation_nullability(scope_node.this, scope_node, null_producing_ids)
                )
                for using_rel in (scope_node.args.get("using") or ()):
                    active_table_ids.update(
                        self._analyze_relation_nullability(using_rel, scope_node, null_producing_ids)
                    )

            candidates = []

            # JOIN ON clauses: evaluate against nullability accumulated from prior joins
            # plus any nested outer joins on the current join's RHS
            for join in joins:
                side, kind, is_asof, is_any, is_positional = self._join_semantics(join)
                rhs_null_producing_ids: t.Set[int] = set()
                rhs_active_ids = self._analyze_relation_nullability(
                    join.this, scope_node, rhs_null_producing_ids
                )

                on_clause = join.args.get("on")
                if on_clause:
                    allowed_nodes = None
                    disallowed_nodes = set(null_producing_ids) | rhs_null_producing_ids
                    if is_any and side != "RIGHT":
                        disallowed_nodes |= rhs_active_ids

                    if side in ("RIGHT", "FULL") or is_positional:
                        # Too dangerous/complex to push down ON conditions for RIGHT/FULL/POSITIONAL (including RIGHT ANTI).
                        pass
                    elif side == "LEFT" or kind == "ANTI" or is_asof:
                        # In A LEFT/ANTI/ASOF JOIN B, you can only safely push down ON conditions to B.
                        # Pushing to A restricts the left side, breaking OUTER/ANTI/ASOF JOIN semantics.
                        if isinstance(join.this, exp.Table):
                            allowed_nodes = {id(join.this)}
                            for c in split_and_conditions(on_clause):
                                candidates.append({
                                    "condition": c,
                                    "allowed_nodes": allowed_nodes,
                                    "disallowed_nodes": disallowed_nodes,
                                })
                    else:
                        for c in split_and_conditions(on_clause):
                            candidates.append({
                                "condition": c,
                                "allowed_nodes": allowed_nodes,
                                "disallowed_nodes": disallowed_nodes,
                            })

                null_producing_ids.update(rhs_null_producing_ids)
                if side == "LEFT":
                    null_producing_ids.update(rhs_active_ids)
                elif side == "RIGHT":
                    null_producing_ids.update(active_table_ids)
                elif side == "FULL" or is_positional:
                    null_producing_ids.update(active_table_ids)
                    null_producing_ids.update(rhs_active_ids)
                if is_asof or (is_any and side != "RIGHT") or (kind in ("ANTI", "SEMI") and side != "RIGHT"):
                    null_producing_ids.update(rhs_active_ids)
                active_table_ids.update(rhs_active_ids)

            # WHERE clause: safe to push only to non-nullable tables in this scope
            where_clause = scope_node.args.get("where")
            if where_clause:
                for marked_node in where_clause.find_all(exp.Column, exp.Dot):
                    if marked_node.args.get("join_mark") and marked_node.find_ancestor(*self.scope_types) is scope_node:
                        base_col = marked_node
                        while isinstance(base_col, exp.Dot):
                            base_col = base_col.this
                        if isinstance(base_col, exp.Column):
                            marked_tbl, _ = self._resolve_column_target(base_col)
                            if marked_tbl is not None and id(marked_tbl) in scope_table_ids:
                                null_producing_ids.add(id(marked_tbl))
                for c in split_and_conditions(where_clause.this):
                    candidates.append({
                        "condition": c,
                        "allowed_nodes": None,
                        "disallowed_nodes": set(null_producing_ids),
                    })

            # Resolve Candidates via the index
            for candidate in candidates:
                condition: exp.Condition = candidate["condition"]
                allowed_nodes = candidate["allowed_nodes"]
                disallowed_nodes = candidate["disallowed_nodes"]

                # Subqueries are inherently multi-table operations; skip them
                if condition.find((exp.Select, exp.Subquery)):
                    continue

                columns = list(condition.find_all(exp.Column))
                if not columns:
                    continue

                target_table_node = None
                col_strip_modes: t.List[t.Tuple[int, str]] = []
                is_pushable = True

                # Check if ALL columns in this condition resolve to the EXACT SAME table
                for idx, col in enumerate(columns):
                    if (
                        not col.table
                        and not col.db
                        and not col.catalog
                        and isinstance(col.this, exp.Identifier)
                        and not col.this.quoted
                        and col.name.upper() == "ROWNUM"
                        and "join_mark" in col.args
                    ):
                        is_pushable = False
                        break
                    if (
                        select_aliases
                        and not col.table
                        and not col.db
                        and not col.catalog
                        and col.name.lower() in select_aliases
                    ):
                        is_pushable = False
                        break
                    col_table_node, strip_mode = self._resolve_column_target(col)

                    if array_join_cols and col_table_node is not None:
                        col_path = self._stripped_column_path(col, strip_mode) + self._trailing_dot_parts(col)
                        if any(
                            (aj_tbl_id is None or aj_tbl_id == id(col_table_node))
                            and len(col_path) >= len(aj_path)
                            and col_path[:len(aj_path)] == aj_path
                            for aj_tbl_id, aj_path in array_join_cols
                        ):
                            is_pushable = False
                            break

                    if (
                        select_aliases
                        and strip_mode == "none"
                        and col.table
                        and not col.db
                        and not col.catalog
                        and col.table.lower() in select_aliases
                    ):
                        is_pushable = False
                        break

                    if not col_table_node:
                        is_pushable = False  # Column is ambiguous or untraceable
                        break

                    if target_table_node is None:
                        target_table_node = col_table_node
                    elif target_table_node is not col_table_node:
                        is_pushable = False  # Condition references multiple tables (e.g. JOIN)
                        break

                    col_strip_modes.append((idx, strip_mode))

                # If the condition exclusively applies to one table in the current scope, strip qualifiers and save it
                if is_pushable and target_table_node:
                    if id(target_table_node) not in scope_table_ids:
                        continue
                    if allowed_nodes is not None and id(target_table_node) not in allowed_nodes:
                        continue
                    if disallowed_nodes and id(target_table_node) in disallowed_nodes:
                        continue

                    clean_cond = condition.copy()
                    clean_cols = list(clean_cond.find_all(exp.Column))
                    for idx, strip_mode in col_strip_modes:
                        col_node = clean_cols[idx]
                        if strip_mode == "full":
                            col_node.set("table", None)
                            col_node.set("db", None)
                            col_node.set("catalog", None)
                        elif strip_mode == "dot_table" and isinstance(col_node.parent, exp.Dot) and col_node.arg_key == "this":
                            replacement = exp.Column(this=col_node.parent.expression.copy())
                            if col_node.parent is clean_cond:
                                clean_cond = replacement
                            else:
                                col_node.parent.replace(replacement)
                        elif strip_mode == "cat_db":
                            col_node.set("db", None)
                            col_node.set("catalog", None)
                        elif strip_mode == "cat":
                            col_node.set("catalog", None)
                        elif strip_mode == "db":
                            col_node.set("db", None)

                    self.node_to_data[id(target_table_node)]._conditions.append(clean_cond)

        # Output Formatting
        for data in self.tables_data:
            conds = data._conditions
            if conds:
                clean_condition = functools.reduce(lambda x, y: exp.and_(x, y), conds)
                data.condition_sql = clean_condition.sql()
                data.condition_node = clean_condition
            else:
                data.condition_sql = None
                data.condition_node = None

        return self.tables_data