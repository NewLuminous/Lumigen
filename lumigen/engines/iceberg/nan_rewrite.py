from __future__ import annotations
import typing as t
from sqlglot import exp

if t.TYPE_CHECKING:
    from utils.sql import TablePushdownExtractor

from engines.iceberg.nan_types import _FloatTypeResolver
from engines.iceberg.parser import IcebergSQLParser
from engines.iceberg.schema_paths import (
    OrderedColInfo,
    _ALWAYS_FLOAT_EXPRS,
    _LIST_ALWAYS_FLOAT_EXPRS,
    _SCOPE_TYPES,
    _ZERO_ARG_FLOAT_EXPRS,
    _ancestor_depth,
    _cast_contains_float,
    _contains_quantified_expr,
    _extract_quantified_rhs,
    _is_float_producing_anon,
    _is_nan_string_literal,
    _is_non_null_literal,
    _is_scientific_float_literal,
    _is_trivial_nan_operand,
    _next_nan_bind_depth,
    _unwrap_subquery,
    collect_all_paths,
    collect_arrow_paths,
    collect_float_paths,
    collect_non_numeric_paths,
    collect_ordered_cols,
    collect_schema_path_info,
    collect_struct_field_orders,
)


def has_ordering_comparisons(parsed_ast: exp.Expression) -> bool:
    """Returns True when parsed_ast contains at least one ordering comparison or BETWEEN."""
    return parsed_ast.find(exp.LT, exp.LTE, exp.GT, exp.GTE, exp.Between) is not None


def has_unsafe_negated_float_pred(where_cond: exp.Expression, float_cols: t.Set[str]) -> bool:
    if not float_cols or not any(c.name.lower() in float_cols for c in where_cond.find_all(exp.Column)):
        return False
    for not_node in where_cond.find_all(exp.Not):
        if any(c.name.lower() in float_cols for c in not_node.find_all(exp.Column)):
            inner = IcebergSQLParser.unwrap_parens(not_node.this)
            if not isinstance(inner, (exp.In, exp.EQ, exp.NEQ)):
                return True
    return False



class _FloatNaNRewriter(_FloatTypeResolver):
    """Rewrites DuckDB float/double ordering predicates to preserve IEEE-754 + SQL 3VL NaN rules."""

    def rewrite(self) -> None:
        has_ord = False
        has_float_src = bool(self.tid_floats or self.alias_floats)
        has_lambdas = False
        for node in self.parsed_ast.walk():
            if not has_lambdas and isinstance(node, exp.Lambda):
                has_lambdas = True
            if not has_ord and isinstance(node, (exp.LT, exp.LTE, exp.GT, exp.GTE, exp.Between)):
                has_ord = True
            if not has_float_src and (
                _cast_contains_float(node)
                or _is_scientific_float_literal(node)
                or isinstance(node, (exp.Div, exp.SafeDivide))
                or (_ZERO_ARG_FLOAT_EXPRS and isinstance(node, _ZERO_ARG_FLOAT_EXPRS))
                or (_ALWAYS_FLOAT_EXPRS and isinstance(node, _ALWAYS_FLOAT_EXPRS))
                or (_LIST_ALWAYS_FLOAT_EXPRS and isinstance(node, _LIST_ALWAYS_FLOAT_EXPRS))
                or (isinstance(node, exp.Anonymous) and _is_float_producing_anon(node))
            ):
                has_float_src = True
            if has_ord and has_float_src and has_lambdas:
                break
        if not has_ord or not has_float_src:
            return

        self._has_lambdas = has_lambdas
        self._guarded_cmp_ids.clear()
        self._resolve_query_node(self.parsed_ast)
        self._expr_kind_cache.clear()
        self._expr_subpaths_cache.clear()
        if self._rewrite_between_nodes():
            self._expr_kind_cache.clear()
            self._expr_subpaths_cache.clear()
        self._rewrite_comparisons()

    def _build_guarded_binary_cmp(
        self,
        cmp_cls: t.Type[exp.Expression],
        l_ref: exp.Expression,
        r_ref: exp.Expression,
        *,
        l_is_float: bool,
        r_is_float: bool,
        l_is_lit: bool,
        r_is_lit: bool,
        check_left: bool = True,
    ) -> exp.Expression:
        # Ordering against a 'NaN' string literal causes DuckDB to coerce 'NaN' -> DOUBLE NaN
        l_nan_str = _is_nan_string_literal(l_ref)
        r_nan_str = _is_nan_string_literal(r_ref)
        if (l_is_float and r_nan_str) or (r_is_float and l_nan_str):
            other_ref, other_is_lit = (l_ref, l_is_lit) if r_nan_str else (r_ref, r_is_lit)
            if other_is_lit or (r_nan_str and not check_left):
                return exp.false()
            return (
                exp.Case()
                .when(exp.Is(this=exp.Paren(this=other_ref.copy()), expression=exp.Null()), exp.Null())
                .else_(exp.false())
            )

        null_checks: t.List[exp.Expression] = []
        # Skip IS NULL when either operand is a non-null literal: ISNAN(NULL) yields NULL -> ELSE falls through to NULL.
        if not l_is_lit and not r_is_lit:
            if check_left:
                null_checks.append(exp.Is(this=exp.Paren(this=l_ref.copy()), expression=exp.Null()))
            null_checks.append(exp.Is(this=exp.Paren(this=r_ref.copy()), expression=exp.Null()))

        nan_checks: t.List[exp.Expression] = []
        if check_left and l_is_float and not l_is_lit:
            nan_checks.append(exp.Anonymous(this="isnan", expressions=[exp.Paren(this=l_ref.copy())]))
        if r_is_float and not r_is_lit:
            nan_checks.append(exp.Anonymous(this="isnan", expressions=[exp.Paren(this=r_ref.copy())]))

        inner_cmp = cmp_cls(this=l_ref.copy(), expression=r_ref.copy())
        self._guarded_cmp_ids.add(id(inner_cmp))
        if not nan_checks:
            return inner_cmp
        nan_cond = exp.or_(*nan_checks) if len(nan_checks) > 1 else nan_checks[0]
        case_node = exp.Case()
        if null_checks:
            null_cond = exp.or_(*null_checks) if len(null_checks) > 1 else null_checks[0]
            case_node = case_node.when(null_cond, exp.Null())
        case_node = case_node.when(nan_cond, exp.false()).else_(inner_cmp)
        return case_node

    def _tuple_uses_float(
        self,
        lhs: exp.Expression,
        rhs: exp.Expression,
        scope: t.Optional[exp.Expression],
    ) -> t.Optional[t.Tuple[exp.Tuple, exp.Tuple]]:
        lu = IcebergSQLParser.unwrap_parens(lhs)
        ru = IcebergSQLParser.unwrap_parens(rhs)
        if not isinstance(lu, exp.Tuple) or not isinstance(ru, exp.Tuple):
            return None
        if not lu.expressions or len(lu.expressions) != len(ru.expressions):
            return None
        for a_i, b_i in zip(lu.expressions, ru.expressions):
            if self._tuple_uses_float(a_i, b_i, scope) is not None:
                return lu, ru
            if self._is_float_expr(a_i, scope) or self._is_float_expr(b_i, scope):
                return lu, ru
        return None

    def _collect_flat_tuple_entries(
        self,
        l_tuple: exp.Tuple,
        r_tuple: exp.Tuple,
        scope: t.Optional[exp.Expression],
        prefix: str,
        operands: t.List[t.Tuple[str, exp.Expression]],
        operand_keys: t.Dict[int, str],
    ) -> t.List[t.Dict[str, t.Any]]:
        """Recursively flattens matching nested tuples so lexicographic comparison evaluates each leaf once."""
        entries: t.List[t.Dict[str, t.Any]] = []

        def _reg(expr: exp.Expression, side_tag: str) -> str:
            eid = id(expr)
            existing = operand_keys.get(eid)
            if existing is not None:
                return existing
            key = f"{prefix}_{side_tag}{len(operands)}"
            operands.append((key, expr))
            operand_keys[eid] = key
            return key

        def _walk(lt: exp.Tuple, rt: exp.Tuple) -> None:
            for a_i, b_i in zip(lt.expressions, rt.expressions):
                au = IcebergSQLParser.unwrap_parens(a_i)
                bu = IcebergSQLParser.unwrap_parens(b_i)
                if (
                    isinstance(au, exp.Tuple)
                    and isinstance(bu, exp.Tuple)
                    and au.expressions
                    and len(au.expressions) == len(bu.expressions)
                ):
                    _walk(au, bu)
                else:
                    entries.append({
                        "lk": _reg(a_i, "l"),
                        "rk": _reg(b_i, "r"),
                        "l_f": self._is_float_expr(a_i, scope),
                        "r_f": self._is_float_expr(b_i, scope),
                        "l_lit": _is_non_null_literal(a_i),
                        "r_lit": _is_non_null_literal(b_i),
                    })

        _walk(l_tuple, r_tuple)
        return entries

    def _render_flat_tuple_cmp(
        self,
        entries: t.List[t.Dict[str, t.Any]],
        refs: t.Dict[str, exp.Expression],
        op_cls: t.Type[exp.Expression],
    ) -> exp.Expression:
        strict_op = exp.LT if op_cls in (exp.LT, exp.LTE) else exp.GT

        def _step(pos: int) -> exp.Expression:
            ent = entries[pos]
            if pos == len(entries) - 1:
                return self._build_guarded_binary_cmp(
                    op_cls,
                    refs[ent["lk"]],
                    refs[ent["rk"]],
                    l_is_float=ent["l_f"],
                    r_is_float=ent["r_f"],
                    l_is_lit=ent["l_lit"],
                    r_is_lit=ent["r_lit"],
                )

            tail = _step(pos + 1)
            a_ref = refs[ent["lk"]]
            b_ref = refs[ent["rk"]]
            if (ent["l_f"] and _is_nan_string_literal(b_ref)) or (ent["r_f"] and _is_nan_string_literal(a_ref)):
                other_ref, other_lit = (a_ref, ent["l_lit"]) if _is_nan_string_literal(b_ref) else (b_ref, ent["r_lit"])
                if other_lit:
                    return exp.false()
                return (
                    exp.Case()
                    .when(exp.Is(this=exp.Paren(this=other_ref.copy()), expression=exp.Null()), exp.Null())
                    .else_(exp.false())
                )

            strict_cmp = strict_op(this=exp.Paren(this=a_ref.copy()), expression=exp.Paren(this=b_ref.copy()))
            self._guarded_cmp_ids.add(id(strict_cmp))
            eq_cmp = exp.EQ(this=exp.Paren(this=a_ref.copy()), expression=exp.Paren(this=b_ref.copy()))

            null_checks: t.List[exp.Expression] = []
            if not ent["l_lit"]:
                null_checks.append(exp.Is(this=exp.Paren(this=a_ref.copy()), expression=exp.Null()))
            if not ent["r_lit"]:
                null_checks.append(exp.Is(this=exp.Paren(this=b_ref.copy()), expression=exp.Null()))
            nan_checks: t.List[exp.Expression] = []
            if ent["l_f"] and not ent["l_lit"]:
                nan_checks.append(exp.Anonymous(this="isnan", expressions=[exp.Paren(this=a_ref.copy())]))
            if ent["r_f"] and not ent["r_lit"]:
                nan_checks.append(exp.Anonymous(this="isnan", expressions=[exp.Paren(this=b_ref.copy())]))

            case_node = exp.Case()
            if null_checks:
                case_node = case_node.when(exp.or_(*null_checks) if len(null_checks) > 1 else null_checks[0], exp.Null())
            if nan_checks:
                case_node = case_node.when(exp.or_(*nan_checks) if len(nan_checks) > 1 else nan_checks[0], exp.false())
            return case_node.when(strict_cmp, exp.true()).when(eq_cmp, tail).else_(exp.false())

        return _step(0)

    def _build_guarded_tuple_cmp(
        self,
        cmp_cls: t.Type[exp.Expression],
        l_tuple: exp.Tuple,
        r_tuple: exp.Tuple,
        scope: t.Optional[exp.Expression],
    ) -> exp.Expression:
        operands: t.List[t.Tuple[str, exp.Expression]] = []
        operand_keys: t.Dict[int, str] = {}
        entries = self._collect_flat_tuple_entries(l_tuple, r_tuple, scope, "t", operands, operand_keys)
        return self._wrap_single_eval_operands(
            operands, lambda refs: self._render_flat_tuple_cmp(entries, refs, cmp_cls)
        )

    def _wrap_single_eval_operands(
        self,
        operands: t.Sequence[t.Tuple[str, exp.Expression]],
        body_builder: t.Callable[[t.Dict[str, exp.Expression]], exp.Expression],
    ) -> exp.Expression:
        """Evaluates non-trivial expressions once per row via LIST_TRANSFORM(LIST_VALUE(expr), __nan_v -> ...)[1]."""
        non_trivial = [(name, expr) for name, expr in operands if not _is_trivial_nan_operand(expr)]
        if not non_trivial:
            refs = {name: expr for name, expr in operands}
            return exp.Paren(this=body_builder(refs))

        depth = _next_nan_bind_depth(non_trivial)
        if len(non_trivial) == 1:
            bind_key, bind_expr = non_trivial[0]
            param_name = f"__nan_v{depth}"
            param_id = exp.to_identifier(param_name)
            refs = {
                name: (param_id.copy() if name == bind_key else expr)
                for name, expr in operands
            }
            array_arg: exp.Expression = bind_expr.copy()
        else:
            param_name = f"__nan_p{depth}"
            param_id = exp.to_identifier(param_name)
            pack_kwargs = [
                exp.Kwarg(this=exp.to_identifier(name), expression=expr.copy())
                for name, expr in non_trivial
            ]
            refs = {
                name: (
                    exp.Anonymous(
                        this="STRUCT_EXTRACT",
                        expressions=[param_id.copy(), exp.Literal.string(name)],
                    )
                    if any(nk == name for nk, _ in non_trivial)
                    else expr
                )
                for name, expr in operands
            }
            array_arg = exp.Anonymous(this="struct_pack", expressions=pack_kwargs)

        body = body_builder(refs)
        transform = exp.Transform(
            this=exp.Anonymous(this="LIST_VALUE", expressions=[array_arg]),
            expression=exp.Lambda(this=body, expressions=[param_id]),
        )
        return exp.Bracket(
            this=exp.Paren(this=transform),
            expressions=[exp.Literal.number(1)],
            offset=1,
        )

    def _rewrite_between_nodes(self) -> bool:
        mutated = False
        for bet_node in sorted(
            self.parsed_ast.find_all(exp.Between),
            key=_ancestor_depth,
            reverse=True,
        ):
            if _contains_quantified_expr(bet_node):
                continue
            bet_scope = bet_node.find_ancestor(*_SCOPE_TYPES)
            val_expr = bet_node.this
            low_expr = bet_node.args["low"]
            high_expr = bet_node.args["high"]
            tup_lo = self._tuple_uses_float(val_expr, low_expr, bet_scope)
            tup_hi = self._tuple_uses_float(val_expr, high_expr, bet_scope)
            if tup_lo is not None or tup_hi is not None:
                is_sym = bool(bet_node.args.get("symmetric"))
                operands: t.List[t.Tuple[str, exp.Expression]] = []
                operand_keys: t.Dict[int, str] = {}

                def _reg_leaf(expr: exp.Expression, prefix: str) -> str:
                    eid = id(expr)
                    existing = operand_keys.get(eid)
                    if existing is not None:
                        return existing
                    key = f"{prefix}_{len(operands)}"
                    operands.append((key, expr))
                    operand_keys[eid] = key
                    return key

                def _pair_expr_builder(
                    op_cls: t.Type[exp.Expression], lhs_e: exp.Expression, rhs_e: exp.Expression, prefix: str
                ) -> t.Callable[[t.Dict[str, exp.Expression]], exp.Expression]:
                    tup = self._tuple_uses_float(lhs_e, rhs_e, bet_scope)
                    if tup is not None:
                        entries = self._collect_flat_tuple_entries(
                            tup[0], tup[1], bet_scope, prefix, operands, operand_keys
                        )
                        return lambda refs, ent=entries, oc=op_cls: self._render_flat_tuple_cmp(ent, refs, oc)
                    lu = IcebergSQLParser.unwrap_parens(lhs_e)
                    ru = IcebergSQLParser.unwrap_parens(rhs_e)
                    if isinstance(lu, exp.Tuple) and isinstance(ru, exp.Tuple):
                        def _bind_tuple_tree(
                            expr: exp.Expression, pfx: str
                        ) -> t.Callable[[t.Dict[str, exp.Expression]], exp.Expression]:
                            u = IcebergSQLParser.unwrap_parens(expr)
                            if isinstance(u, exp.Tuple):
                                child_builders = [
                                    _bind_tuple_tree(sub, f"{pfx}_{idx}")
                                    for idx, sub in enumerate(u.expressions)
                                ]
                                return lambda refs, cb=child_builders: exp.Tuple(
                                    expressions=[b(refs) for b in cb]
                                )
                            key = _reg_leaf(expr, pfx)
                            return lambda refs, k=key: refs[k].copy()

                        l_builder = _bind_tuple_tree(lu, f"{prefix}_l")
                        r_builder = _bind_tuple_tree(ru, f"{prefix}_r")

                        def _passthrough(
                            refs: t.Dict[str, exp.Expression],
                            oc=op_cls,
                            lb=l_builder,
                            rb=r_builder,
                        ) -> exp.Expression:
                            node = oc(this=lb(refs), expression=rb(refs))
                            self._guarded_cmp_ids.add(id(node))
                            return node

                        return _passthrough
                    lk = _reg_leaf(lhs_e, f"{prefix}_l")
                    rk = _reg_leaf(rhs_e, f"{prefix}_r")
                    lf = self._is_float_expr(lhs_e, bet_scope)
                    rf = self._is_float_expr(rhs_e, bet_scope)
                    ll = _is_non_null_literal(lhs_e)
                    rl = _is_non_null_literal(rhs_e)
                    return lambda refs, oc=op_cls, a=lk, b=rk, l_f=lf, r_f=rf, l_l=ll, r_l=rl: (
                        self._build_guarded_binary_cmp(
                            oc, refs[a], refs[b], l_is_float=l_f, r_is_float=r_f, l_is_lit=l_l, r_is_lit=r_l
                        )
                    )

                b_g_lo = _pair_expr_builder(exp.GTE, val_expr, low_expr, "gl")
                b_l_hi = _pair_expr_builder(exp.LTE, val_expr, high_expr, "lh")
                if is_sym:
                    b_g_hi = _pair_expr_builder(exp.GTE, val_expr, high_expr, "gh")
                    b_l_lo = _pair_expr_builder(exp.LTE, val_expr, low_expr, "ll")

                    def _sym_body(refs: t.Dict[str, exp.Expression]) -> exp.Expression:
                        fwd = exp.and_(exp.Paren(this=b_g_lo(refs)), exp.Paren(this=b_l_hi(refs)))
                        rev = exp.and_(exp.Paren(this=b_g_hi(refs)), exp.Paren(this=b_l_lo(refs)))
                        return exp.or_(exp.Paren(this=fwd), exp.Paren(this=rev))

                    bet_node.replace(self._wrap_single_eval_operands(operands, _sym_body))
                else:
                    bet_node.replace(
                        self._wrap_single_eval_operands(
                            operands,
                            lambda refs: exp.and_(exp.Paren(this=b_g_lo(refs)), exp.Paren(this=b_l_hi(refs))),
                        )
                    )
                mutated = True
                continue

            val_f = self._is_float_expr(val_expr, bet_scope)
            low_f = self._is_float_expr(low_expr, bet_scope)
            high_f = self._is_float_expr(high_expr, bet_scope)
            if not (val_f or low_f or high_f):
                continue

            is_sym = bool(bet_node.args.get("symmetric"))
            has_nan_str = (
                (val_f and (_is_nan_string_literal(low_expr) or _is_nan_string_literal(high_expr)))
                or ((low_f or high_f) and _is_nan_string_literal(val_expr))
            )
            if (
                not has_nan_str
                and _is_trivial_nan_operand(val_expr)
                and _is_trivial_nan_operand(low_expr)
                and _is_trivial_nan_operand(high_expr)
            ):
                if is_sym:
                    replacement = exp.Paren(
                        this=exp.or_(
                            exp.Paren(
                                this=exp.and_(
                                    exp.GTE(this=val_expr.copy(), expression=low_expr.copy()),
                                    exp.LTE(this=val_expr.copy(), expression=high_expr.copy()),
                                )
                            ),
                            exp.Paren(
                                this=exp.and_(
                                    exp.GTE(this=val_expr.copy(), expression=high_expr.copy()),
                                    exp.LTE(this=val_expr.copy(), expression=low_expr.copy()),
                                )
                            ),
                        )
                    )
                else:
                    replacement = exp.Paren(
                        this=exp.and_(
                            exp.GTE(this=val_expr.copy(), expression=low_expr.copy()),
                            exp.LTE(this=val_expr.copy(), expression=high_expr.copy()),
                        )
                    )
                bet_node.replace(replacement)
                mutated = True
                continue

            val_lit = _is_non_null_literal(val_expr)
            low_lit = _is_non_null_literal(low_expr)
            high_lit = _is_non_null_literal(high_expr)

            def _bet_body(refs: t.Dict[str, exp.Expression]) -> exp.Expression:
                x_ref, lo_ref, hi_ref = refs["x"], refs["lo"], refs["hi"]
                hoist_x_nan = val_f and not val_lit
                g_lo = self._build_guarded_binary_cmp(
                    exp.GTE, x_ref, lo_ref, l_is_float=val_f, r_is_float=low_f,
                    l_is_lit=val_lit, r_is_lit=low_lit, check_left=not hoist_x_nan,
                )
                l_hi = self._build_guarded_binary_cmp(
                    exp.LTE, x_ref, hi_ref, l_is_float=val_f, r_is_float=high_f,
                    l_is_lit=val_lit, r_is_lit=high_lit, check_left=not hoist_x_nan,
                )
                fwd = exp.and_(exp.Paren(this=g_lo), exp.Paren(this=l_hi))
                if not is_sym:
                    core_expr: exp.Expression = fwd
                else:
                    g_hi = self._build_guarded_binary_cmp(
                        exp.GTE, x_ref, hi_ref, l_is_float=val_f, r_is_float=high_f,
                        l_is_lit=val_lit, r_is_lit=high_lit, check_left=not hoist_x_nan,
                    )
                    l_lo = self._build_guarded_binary_cmp(
                        exp.LTE, x_ref, lo_ref, l_is_float=val_f, r_is_float=low_f,
                        l_is_lit=val_lit, r_is_lit=low_lit, check_left=not hoist_x_nan,
                    )
                    rev = exp.and_(exp.Paren(this=g_hi), exp.Paren(this=l_lo))
                    core_expr = exp.or_(exp.Paren(this=fwd), exp.Paren(this=rev))
                if not hoist_x_nan:
                    return core_expr
                nan_res: exp.Expression = exp.false()
                if not low_lit and not high_lit:
                    nan_res = (
                        exp.Case()
                        .when(
                            exp.and_(
                                exp.Is(this=exp.Paren(this=lo_ref.copy()), expression=exp.Null()),
                                exp.Is(this=exp.Paren(this=hi_ref.copy()), expression=exp.Null()),
                            ),
                            exp.Null(),
                        )
                        .else_(exp.false())
                    )
                return (
                    exp.Case()
                    .when(exp.Is(this=exp.Paren(this=x_ref.copy()), expression=exp.Null()), exp.Null())
                    .when(exp.Anonymous(this="isnan", expressions=[exp.Paren(this=x_ref.copy())]), nan_res)
                    .else_(exp.Paren(this=core_expr))
                )

            bet_node.replace(
                self._wrap_single_eval_operands([("x", val_expr), ("lo", low_expr), ("hi", high_expr)], _bet_body)
            )
            mutated = True
        return mutated

    def _rewrite_quantified_comparison(
        self,
        cmp_node: exp.Expression,
        cmp_scope: t.Optional[exp.Expression],
        quant_idx: int,
    ) -> bool:
        if _contains_quantified_expr(cmp_node.this):
            return False
        parsed_quant = _extract_quantified_rhs(cmp_node.expression)
        if parsed_quant is None:
            return False
        is_all, inner = parsed_quant
        rhs_inner = _unwrap_subquery(inner)
        lhs = cmp_node.this
        lhs_is_float = self._is_float_expr(lhs, cmp_scope)
        is_array_rhs = not isinstance(rhs_inner, (exp.Select, exp.SetOperation, exp.Values, exp.Subquery))
        if not is_array_rhs:
            rhs_is_float = self._is_float_expr(rhs_inner, cmp_scope)
        else:
            rhs_is_float = self._container_element_kind(rhs_inner, cmp_scope) == "float"
        if not lhs_is_float and not rhs_is_float:
            return False

        lhs_is_lit = _is_non_null_literal(lhs)
        lhs_is_nan_str = rhs_is_float and _is_nan_string_literal(lhs)
        if not lhs_is_nan_str and not rhs_is_float and (not lhs_is_float or lhs_is_lit):
            return False

        q_alias = f"__nan_q{quant_idx}"
        v_alias = f"__nan_v{quant_idx}"
        v_col = exp.column(v_alias, table=q_alias)

        def _make_from_src() -> exp.Expression:
            table_alias = exp.TableAlias(
                this=exp.to_identifier(q_alias),
                columns=[exp.to_identifier(v_alias)],
            )
            if not is_array_rhs:
                return exp.Subquery(this=rhs_inner.copy(), alias=table_alias)
            return exp.Unnest(expressions=[rhs_inner.copy()], alias=table_alias)

        is_min_bound = (is_all and isinstance(cmp_node, (exp.LT, exp.LTE))) or (
            (not is_all) and isinstance(cmp_node, (exp.GT, exp.GTE))
        )
        bound_fn = "MIN" if is_min_bound else "MAX"
        list_bound_fn = "list_min" if is_min_bound else "list_max"

        if lhs_is_nan_str and not is_array_rhs:
            c_col = exp.Count(this=exp.Star())
            nn_col = exp.Count(this=v_col.copy())
            if is_all:
                agg_case = (
                    exp.Case()
                    .when(exp.EQ(this=c_col, expression=exp.Literal.number(0)), exp.true())
                    .when(exp.GT(this=nn_col, expression=exp.Literal.number(0)), exp.false())
                    .else_(exp.Null())
                )
            else:
                agg_case = (
                    exp.Case()
                    .when(exp.EQ(this=c_col, expression=exp.Literal.number(0)), exp.false())
                    .when(exp.GT(this=c_col.copy(), expression=nn_col), exp.Null())
                    .else_(exp.false())
                )
            quant_expr: exp.Expression = exp.Subquery(this=exp.select(agg_case).from_(_make_from_src()))
            cmp_node.replace(quant_expr)
            return True

        def _struct_field(s_ref: exp.Expression, fname: str) -> exp.Expression:
            return exp.Anonymous(this="STRUCT_EXTRACT", expressions=[s_ref.copy(), exp.Literal.string(fname)])

        def _eval_from_summary(
            l_ref: t.Optional[exp.Expression],
            c_ref: exp.Expression,
            nn_ref: exp.Expression,
            hn_ref: t.Optional[exp.Expression],
            bnd_ref: exp.Expression,
        ) -> exp.Expression:
            empty_res = exp.true() if is_all else exp.false()
            has_null = exp.GT(this=c_ref.copy(), expression=nn_ref.copy())
            self._guarded_cmp_ids.add(id(has_null))
            c_is_zero = exp.EQ(this=c_ref.copy(), expression=exp.Literal.number(0))

            if lhs_is_nan_str:
                if is_all:
                    nn_gt_zero = exp.GT(this=nn_ref.copy(), expression=exp.Literal.number(0))
                    self._guarded_cmp_ids.add(id(nn_gt_zero))
                    return exp.Case().when(c_is_zero, exp.true()).when(nn_gt_zero, exp.false()).else_(exp.Null())
                return exp.Case().when(c_is_zero, exp.false()).when(has_null, exp.Null()).else_(exp.false())

            assert l_ref is not None
            case_node = exp.Case().when(c_is_zero, empty_res)
            if not lhs_is_lit:
                case_node = case_node.when(exp.Is(this=exp.Paren(this=l_ref.copy()), expression=exp.Null()), exp.Null())
            if lhs_is_float and not lhs_is_lit:
                if is_all:
                    nn_gt_zero = exp.GT(this=nn_ref.copy(), expression=exp.Literal.number(0))
                    self._guarded_cmp_ids.add(id(nn_gt_zero))
                    nan_inner: exp.Expression = exp.Case().when(nn_gt_zero, exp.false()).else_(exp.Null())
                else:
                    nan_inner = exp.Case().when(has_null.copy(), exp.Null()).else_(exp.false())
                case_node = case_node.when(
                    exp.Anonymous(this="isnan", expressions=[exp.Paren(this=l_ref.copy())]),
                    exp.Paren(this=nan_inner),
                )

            bnd_cmp = type(cmp_node)(this=exp.Paren(this=l_ref.copy()), expression=exp.Paren(this=bnd_ref.copy()))
            self._guarded_cmp_ids.add(id(bnd_cmp))
            bnd_not_null = exp.Not(this=exp.Is(this=bnd_ref.copy(), expression=exp.Null()))
            if is_all:
                if hn_ref is not None:
                    case_node = case_node.when(hn_ref.copy(), exp.false())
                hit_res = exp.Case().when(has_null.copy(), exp.Null()).else_(exp.true())
                case_node = case_node.when(
                    bnd_not_null,
                    exp.Paren(this=exp.Case().when(bnd_cmp, hit_res).else_(exp.false())),
                ).when(has_null, exp.Null()).else_(exp.true())
            else:
                hit_cond = exp.and_(bnd_not_null, exp.Paren(this=bnd_cmp))
                case_node = case_node.when(hit_cond, exp.true()).when(has_null, exp.Null()).else_(exp.false())
            return exp.Paren(this=case_node)

        if not is_array_rhs:
            c_agg = exp.Count(this=exp.Star())
            nn_agg = exp.Count(this=v_col.copy())
            if rhs_is_float:
                v_clean: exp.Expression = (
                    exp.Case()
                    .when(exp.Anonymous(this="isnan", expressions=[v_col.copy()]), exp.Null())
                    .else_(v_col.copy())
                )
                hn_agg: exp.Expression = exp.Coalesce(
                    this=exp.Anonymous(
                        this="BOOL_OR",
                        expressions=[exp.Anonymous(this="isnan", expressions=[v_col.copy()])],
                    ),
                    expressions=[exp.false()],
                )
            else:
                v_clean = v_col.copy()
                hn_agg = exp.false()
            bnd_agg = exp.Anonymous(this=bound_fn, expressions=[v_clean])
            pack_expr = exp.Anonymous(
                this="STRUCT_PACK",
                expressions=[
                    exp.Kwarg(this=exp.to_identifier("c"), expression=c_agg),
                    exp.Kwarg(this=exp.to_identifier("nn"), expression=nn_agg),
                    exp.Kwarg(this=exp.to_identifier("hn"), expression=hn_agg),
                    exp.Kwarg(this=exp.to_identifier("b"), expression=bnd_agg),
                ],
            )
            summary_subq = exp.Subquery(this=exp.select(pack_expr).from_(_make_from_src()))
            operands: t.List[t.Tuple[str, exp.Expression]] = []
            if not lhs_is_lit and not lhs_is_nan_str:
                operands.append(("l", lhs))
            operands.append(("s", summary_subq))

            def _subq_body(refs: t.Dict[str, exp.Expression]) -> exp.Expression:
                s_ref = refs["s"]
                return _eval_from_summary(
                    refs.get("l") if (not lhs_is_lit and not lhs_is_nan_str) else lhs,
                    _struct_field(s_ref, "c"),
                    _struct_field(s_ref, "nn"),
                    _struct_field(s_ref, "hn") if rhs_is_float else None,
                    _struct_field(s_ref, "b"),
                )

            quant_expr = self._wrap_single_eval_operands(operands, _subq_body)
        else:
            operands = []
            if not lhs_is_lit and not lhs_is_nan_str:
                operands.append(("l", lhs))
            operands.append(("ra", rhs_inner))

            def _arr_body(refs: t.Dict[str, exp.Expression]) -> exp.Expression:
                ra_ref = refs["ra"]
                elem_id = exp.to_identifier(f"__nan_e{quant_idx}")
                c_expr = exp.Anonymous(this="len", expressions=[ra_ref.copy()])
                nn_expr = exp.Anonymous(
                    this="len",
                    expressions=[
                        exp.Anonymous(
                            this="list_filter",
                            expressions=[
                                ra_ref.copy(),
                                exp.Lambda(
                                    this=exp.Not(this=exp.Is(this=elem_id.copy(), expression=exp.Null())),
                                    expressions=[elem_id.copy()],
                                ),
                            ],
                        )
                    ],
                )
                if rhs_is_float:
                    is_nan_e = exp.Anonymous(this="isnan", expressions=[elem_id.copy()])
                    hn_expr: t.Optional[exp.Expression] = exp.Coalesce(
                        this=exp.Anonymous(
                            this="list_bool_or",
                            expressions=[
                                exp.Anonymous(
                                    this="list_transform",
                                    expressions=[ra_ref.copy(), exp.Lambda(this=is_nan_e.copy(), expressions=[elem_id.copy()])],
                                )
                            ],
                        ),
                        expressions=[exp.false()],
                    )
                    clean_list: exp.Expression = exp.Anonymous(
                        this="list_transform",
                        expressions=[
                            ra_ref.copy(),
                            exp.Lambda(
                                this=exp.Case().when(is_nan_e, exp.Null()).else_(elem_id.copy()),
                                expressions=[elem_id.copy()],
                            ),
                        ],
                    )
                else:
                    hn_expr = None
                    clean_list = ra_ref.copy()
                bnd_expr = exp.Anonymous(this=list_bound_fn, expressions=[clean_list])
                inner_res = _eval_from_summary(
                    refs.get("l") if (not lhs_is_lit and not lhs_is_nan_str) else lhs,
                    c_expr,
                    nn_expr,
                    hn_expr,
                    bnd_expr,
                )
                return (
                    exp.Case()
                    .when(exp.Is(this=exp.Paren(this=ra_ref.copy()), expression=exp.Null()), exp.Null())
                    .else_(inner_res)
                )

            quant_expr = self._wrap_single_eval_operands(operands, _arr_body)

        cmp_node.replace(quant_expr)
        return True

    def _rewrite_comparisons(self) -> None:
        quant_counter = 0
        for cmp_node in sorted(
            self.parsed_ast.find_all(exp.LT, exp.LTE, exp.GT, exp.GTE),
            key=_ancestor_depth,
            reverse=True,
        ):
            if id(cmp_node) in self._guarded_cmp_ids:
                continue
            cmp_scope = cmp_node.find_ancestor(*_SCOPE_TYPES)
            if _extract_quantified_rhs(cmp_node.expression) is not None:
                if self._rewrite_quantified_comparison(cmp_node, cmp_scope, quant_counter + 1):
                    quant_counter += 1
                continue

            if _contains_quantified_expr(cmp_node):
                continue
            tuple_pair = self._tuple_uses_float(cmp_node.this, cmp_node.expression, cmp_scope)
            if tuple_pair is not None:
                cmp_node.replace(
                    self._build_guarded_tuple_cmp(type(cmp_node), tuple_pair[0], tuple_pair[1], cmp_scope)
                )
                continue

            lhs_is_float = self._is_float_expr(cmp_node.this, cmp_scope)
            rhs_is_float = self._is_float_expr(cmp_node.expression, cmp_scope)
            if not (lhs_is_float or rhs_is_float):
                continue

            lhs_lit = _is_non_null_literal(cmp_node.this)
            rhs_lit = _is_non_null_literal(cmp_node.expression)
            has_nan_str_pair = (
                (lhs_is_float and _is_nan_string_literal(cmp_node.expression))
                or (rhs_is_float and _is_nan_string_literal(cmp_node.this))
            )
            if not has_nan_str_pair and (not lhs_is_float or lhs_lit) and (not rhs_is_float or rhs_lit):
                continue

            cmp_cls = type(cmp_node)
            cmp_node.replace(
                self._wrap_single_eval_operands(
                    [("l", cmp_node.this), ("r", cmp_node.expression)],
                    lambda refs: self._build_guarded_binary_cmp(
                        cmp_cls,
                        refs["l"],
                        refs["r"],
                        l_is_float=lhs_is_float,
                        r_is_float=rhs_is_float,
                        l_is_lit=lhs_lit,
                        r_is_lit=rhs_lit,
                    ),
                )
            )


def rewrite_float_nan_comparisons(
    parsed_ast: exp.Expression,
    extractor: t.Optional[TablePushdownExtractor] = None,
    float_cols_by_tid: t.Optional[t.Dict[int, t.Set[str]]] = None,
    float_cols_by_alias: t.Optional[t.Dict[str, t.Set[str]]] = None,
    all_cols_by_tid: t.Optional[t.Dict[int, t.Set[str]]] = None,
    all_cols_by_alias: t.Optional[t.Dict[str, t.Set[str]]] = None,
    non_numeric_cols_by_tid: t.Optional[t.Dict[int, t.Set[str]]] = None,
    non_numeric_cols_by_alias: t.Optional[t.Dict[str, t.Set[str]]] = None,
    ordered_cols_by_tid: t.Optional[t.Dict[int, t.List[OrderedColInfo]]] = None,
    struct_orders_by_tid: t.Optional[t.Dict[int, t.Dict[str, t.List[str]]]] = None,
) -> None:
    """Aligns DuckDB float/double ordering (`<`, `<=`, `>`, `>=`, `BETWEEN`) with IEEE-754 + SQL 3VL NaN semantics."""
    _FloatNaNRewriter(
        parsed_ast=parsed_ast,
        extractor=extractor,
        float_cols_by_tid=float_cols_by_tid,
        float_cols_by_alias=float_cols_by_alias,
        all_cols_by_tid=all_cols_by_tid,
        all_cols_by_alias=all_cols_by_alias,
        non_numeric_cols_by_tid=non_numeric_cols_by_tid,
        non_numeric_cols_by_alias=non_numeric_cols_by_alias,
        ordered_cols_by_tid=ordered_cols_by_tid,
        struct_orders_by_tid=struct_orders_by_tid,
    ).rewrite()
