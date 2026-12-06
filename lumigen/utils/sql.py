from __future__ import annotations
import typing as t
import functools
from dataclasses import dataclass, field
from collections import defaultdict
from sqlglot import exp, parse_one, ParseError, Dialect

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
            except ParseError:
                pass  # Fall through to the generic parser

        if parsed_expression is None:
            try:
                parsed_expression = parse_one(query)
            except ParseError as e:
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

    # Extract all CTEs into a dictionary for alias resolution
    ctes = {}
    for cte in query_exp.find_all(exp.CTE):
        ctes[cte.alias] = cte.this

    def _resolve_table(node: exp.Expression, visited: t.Optional[t.Set[int]] = None) -> t.Optional[t.Union[exp.Table, exp.Identifier]]:
        if visited is None:
            visited = set()

        if node is None:
            return None
            
        node_id = id(node)
        if node_id in visited:
            return None  # Prevent infinite loops on recursive CTEs
        visited.add(node_id)
        
        if isinstance(node, (exp.Table, exp.Identifier)):
            if node.name in ctes:
                return _resolve_table(ctes[node.name], visited)
            return node
        elif isinstance(node, exp.Create):
            return _resolve_table(t.cast("exp.Expression", node.this).find(exp.Table), visited)
        elif isinstance(node, (exp.Drop, exp.Insert, exp.Merge, exp.Describe, exp.Subquery, exp.Schema)):
            return _resolve_table(node.this, visited)
        elif isinstance(node, exp.TruncateTable):
            return _resolve_table(node.find(exp.Table), visited)
        elif isinstance(node, exp.Select):
            from_exp = t.cast("exp.From", node.args.get("from_") or node.args["from"])
            if from_exp:
                return _resolve_table(from_exp.this, visited)
        elif isinstance(node, exp.Union):
            # Take the main table from the first statement in the UNION
            return _resolve_table(node.this, visited)
            
        return None

    # Start resolving from the top level
    table_name = _resolve_table(query_exp)

    # Fallback to the original generic search if exact resolution completely failed
    if not table_name:
        if isinstance(query_exp, exp.Select):
            from_exp = query_exp.find(exp.From) or query_exp
        else:
            from_exp = query_exp
        table_exp = from_exp.find(exp.Table) or from_exp
        if isinstance(table_exp, exp.Table):
            table_name = table_exp
        else:
            table_name = table_exp.find(exp.Identifier)

    if not isinstance(table_name, (exp.Identifier, exp.Table)):
        raise ValueError(f"Could not extract a main table from the query: {str(query)[:100]}...")
    
    if isinstance(table_name, exp.Table):
        if table_name.name:
            # Only keep the identifiers
            table_name = exp.table_(*table_name.parts[::-1])
        else:
            raise ValueError(f"Query uses a table-generating function; no physical table found: {str(query)[:100]}...")
    if quoted is not None:
        for identifier_exp in table_name.find_all(exp.Identifier):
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
    except ValueError:
        return str(table_name)
    except ParseError:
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
    generator = dialect.generator(identify=identify_setting)

    # 2. Create a dummy Identifier expression. It's crucial to start with `quoted=False`
    #    to test the dialect's default behavior for an unquoted name.
    identifier_node = exp.to_identifier(name, quoted=False)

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
    escaped_end = dialect.IDENTIFIER_END * 2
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
        self.tables_data: t.List[ExtractedTablePushdown] = []
        self.node_to_data: t.Dict[int, ExtractedTablePushdown] = {}
        self.cte_aliases = {cte.alias.lower() for cte in parsed_ast.find_all(exp.CTE) if cte.alias}

        # Find all tables and group them by their immediate parent scope
        for table_exp in parsed_ast.find_all(exp.Table):
            scope = table_exp.find_ancestor(*self.scope_types)
            scope_id = id(scope) if scope else 'root'

            if not table_exp.name:
                if isinstance(table_exp.parent, (exp.From, exp.Join)):
                    self.relation_count_by_scope[scope_id] += 1
                    if table_exp.alias:
                        self.non_physical_aliases_by_scope[scope_id].add(table_exp.alias.lower())
                continue

            if not table_exp.db and not table_exp.catalog and table_exp.name.lower() in visible_cte_map(table_exp):
                if isinstance(table_exp.parent, (exp.From, exp.Join)):
                    self.relation_count_by_scope[scope_id] += 1
                    self.non_physical_aliases_by_scope[scope_id].add(table_exp.alias_or_name.lower())
                continue

            self.tables_by_scope[scope_id].append(table_exp)
            self.relation_count_by_scope[scope_id] += 1

            data = ExtractedTablePushdown(
                table_node=table_exp,
                table_name=table_exp.name,
                alias=table_exp.alias_or_name
            )
            self.tables_data.append(data)
            self.node_to_data[id(table_exp)] = data

        # Track non-physical FROM/JOIN relations (subqueries, VALUES, UNNEST) per scope
        non_physical_types = tuple(
            cls for cls in (exp.Subquery, exp.Values, getattr(exp, "Unnest", None)) if cls is not None
        )
        for rel_exp in parsed_ast.find_all(*non_physical_types):
            if isinstance(rel_exp.parent, (exp.From, exp.Join)):
                scope = rel_exp.find_ancestor(*self.scope_types)
                scope_id = id(scope) if scope else 'root'
                self.relation_count_by_scope[scope_id] += 1
                if rel_exp.alias:
                    self.non_physical_aliases_by_scope[scope_id].add(rel_exp.alias.lower())

        # Track LATERAL relations (FROM/JOIN lateral subqueries & UNNEST, or Spark LATERAL VIEW)
        for lat_exp in parsed_ast.find_all(exp.Lateral):
            if isinstance(lat_exp.parent, (exp.From, exp.Join, exp.Select, exp.Table, exp.Subquery)):
                scope = lat_exp.find_ancestor(*self.scope_types)
                scope_id = id(scope) if scope else 'root'
                self.relation_count_by_scope[scope_id] += 1
                if lat_exp.alias:
                    self.non_physical_aliases_by_scope[scope_id].add(lat_exp.alias.lower())
                if isinstance(lat_exp.this, exp.Expression) and lat_exp.this.alias:
                    self.non_physical_aliases_by_scope[scope_id].add(lat_exp.this.alias.lower())

    def _resolve_qualified_in_scope(
        self,
        tables_in_scope: t.Sequence[exp.Table],
        col_table_lower: str,
        col_db_lower: str,
        col_cat_lower: str,
    ) -> t.Optional[exp.Table]:
        matches = [
            table_exp
            for table_exp in tables_in_scope
            if (
                col_table_lower == table_exp.name.lower()
                and not table_exp.alias
                and col_db_lower == (table_exp.db or "").lower()
                and (not col_cat_lower or col_cat_lower == (table_exp.catalog or "").lower())
            )
        ]
        if len(matches) == 1:
            return matches[0]
        # Distinct catalog qualifiers disambiguate identically named db.table entries
        distinct = {
            ((t.catalog or "").lower(), (t.db or "").lower(), t.name.lower())
            for t in matches
        }
        if len(distinct) == 1 and matches:
            return matches[0]
        return None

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
                    matched = self._resolve_qualified_in_scope(
                        tables_in_scope, col_table_lower, col_db_lower, col_cat_lower
                    )
                    if matched is not None:
                        return matched
                else:
                    # CASE 1: Single-qualifier Column (e.g., t.amount or tbl.amount)
                    for table_exp in tables_in_scope:
                        if col_table_lower == (table_exp.alias or "").lower():
                            return table_exp

                    if col_table_lower in self.non_physical_aliases_by_scope.get(scope_id, ()):
                        return None

                    found_results = {
                        (
                            (table_exp.catalog or "").lower(),
                            (table_exp.db or "").lower(),
                            table_exp.alias_or_name.lower(),
                        )
                        for table_exp in tables_in_scope
                        if col_table_lower == table_exp.alias_or_name.lower()
                    }
                    if len(found_results) == 1:
                        res_cat, res_db, res_tbl = found_results.pop()
                        for table_exp in tables_in_scope:
                            if (
                                table_exp.alias_or_name.lower() == res_tbl
                                and (table_exp.db or "").lower() == res_db
                                and (table_exp.catalog or "").lower() == res_cat
                            ):
                                return table_exp
            else:
                # CASE 2: Unqualified Column (e.g., amount)
                rel_count = self.relation_count_by_scope.get(scope_id, 0)
                if len(tables_in_scope) == 1 and rel_count == 1:
                    return tables_in_scope[0]
                if len(tables_in_scope) > 1 or rel_count >= 1:
                    # Ambiguous across multiple relations or belongs to a non-physical relation in this scope
                    return None

            # Try Outer Scope (Correlated subqueries)
            if current_scope and current_scope.parent:
                current_scope = current_scope.parent.find_ancestor(*self.scope_types)
            else:
                break

        return None

    def _has_enclosing_non_physical_alias(self, start_scope: t.Optional[exp.Expression], alias_lower: str) -> bool:
        curr = start_scope
        while True:
            sc_id = id(curr) if curr else 'root'
            if alias_lower in self.non_physical_aliases_by_scope.get(sc_id, ()):
                return True
            if curr and curr.parent:
                curr = curr.parent.find_ancestor(*self.scope_types)
            else:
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
                # 4-part: db.tbl.struct.field (cat=db, db=tbl) or 5-part cat.db.tbl.struct.field
                unaliased_db_matches = [
                    t for t in tables_in_scope
                    if not t.alias and (t.db or "").lower() == col_cat_lower and t.name.lower() == col_db_lower
                ]
                if len(unaliased_db_matches) == 1:
                    return unaliased_db_matches[0], "cat_db"
                leaf_matches = [t for t in tables_in_scope if t.alias_or_name.lower() == col_cat_lower]
                if len(leaf_matches) == 1:
                    return leaf_matches[0], "cat"
            elif col_db_lower and not col_cat_lower:
                # 3-part: t.struct.field or tbl.struct.field
                alias_matches = [t for t in tables_in_scope if (t.alias or "").lower() == col_db_lower]
                if len(alias_matches) == 1:
                    return alias_matches[0], "db"
                if col_db_lower in self.non_physical_aliases_by_scope.get(scope_id, ()):
                    return None, "none"
                unaliased_matches = [t for t in tables_in_scope if not t.alias and t.name.lower() == col_db_lower]
                if len(unaliased_matches) == 1:
                    return unaliased_matches[0], "db"
            else:
                # 2-part: struct.field on a single unambiguous table in scope
                if len(tables_in_scope) == 1 and rel_count == 1:
                    if not self._has_enclosing_non_physical_alias(current_scope, col_table_lower):
                        return tables_in_scope[0], "none"
                    return None, "none"
                if len(tables_in_scope) > 0 or rel_count > 0:
                    return None, "none"

            if current_scope and current_scope.parent:
                current_scope = current_scope.parent.find_ancestor(*self.scope_types)
            else:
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
            # Track tables on the nullable side of outer joins so WHERE filters never prune away unmatched NULL rows
            null_producing_ids: t.Set[int] = set()
            active_table_ids: t.Set[int] = set()
            from_clause = scope_node.args.get("from_") or scope_node.args.get("from")
            if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Table) and id(from_clause.this) in self.node_to_data:
                active_table_ids.add(id(from_clause.this))
            joins: t.List[exp.Join] = scope_node.args.get("joins") or []
            for join in joins:
                side = (join.args.get("side") or "INNER").upper()
                right_id = id(join.this) if (isinstance(join.this, exp.Table) and id(join.this) in self.node_to_data) else None
                if side == "LEFT":
                    if right_id is not None:
                        null_producing_ids.add(right_id)
                elif side == "RIGHT":
                    null_producing_ids.update(active_table_ids)
                elif side == "FULL":
                    null_producing_ids.update(active_table_ids)
                    if right_id is not None:
                        null_producing_ids.add(right_id)
                if right_id is not None:
                    active_table_ids.add(right_id)

            # Gather candidate conditions from WHERE and ON clauses
            candidates = []

            # WHERE clause: safe to push only to non-nullable tables in this scope
            where_clause = scope_node.args.get("where")
            if where_clause:
                for c in split_and_conditions(where_clause.this):
                    candidates.append({"condition": c, "allowed_nodes": None, "disallowed_nodes": null_producing_ids})

            # JOIN ON clauses: extract conditions, but enforce outer-join safety rules
            for join in joins:
                on_clause = join.args.get("on")
                if on_clause:
                    side = (join.args.get("side") or "INNER").upper()
                    kind = (join.args.get("kind") or "").upper()
                    allowed_nodes = None

                    if side == "LEFT" or kind == "ANTI":
                        # In A LEFT/ANTI JOIN B, you can only safely push down ON conditions to B.
                        # Pushing to A restricts the left side, breaking OUTER/ANTI JOIN semantics.
                        if isinstance(join.this, exp.Table):
                            allowed_nodes = {id(join.this)}
                        else:
                            continue
                    elif side in ("RIGHT", "FULL"):
                        # Too dangerous/complex to push down ON conditions for RIGHT/FULL blindly.
                        continue

                    for c in split_and_conditions(on_clause):
                        candidates.append({"condition": c, "allowed_nodes": allowed_nodes, "disallowed_nodes": None})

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
                    col_table_node, strip_mode = self._resolve_column_target(col)

                    if not col_table_node:
                        is_pushable = False  # Column is ambiguous or untraceable
                        break

                    if target_table_node is None:
                        target_table_node = col_table_node
                    elif target_table_node is not col_table_node:
                        is_pushable = False  # Condition references multiple tables (e.g. JOIN)
                        break

                    col_strip_modes.append((idx, strip_mode))

                # If the condition exclusively applies to one table, strip table qualifiers per column and save it
                if is_pushable and target_table_node:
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