from __future__ import annotations
import typing as t
from sqlglot import exp

if t.TYPE_CHECKING:
    from utils.sql import TablePushdownExtractor

from engines.iceberg.parser import IcebergSQLParser
from engines.iceberg.schema_paths import (
    OrderedColInfo,
    _ALWAYS_FLOAT_EXPRS,
    _ARRAY_APPEND_EXP,
    _ARRAY_INSERT_EXP,
    _ARRAY_PASSTHROUGH_ANON_NAMES,
    _ARRAY_PASSTHROUGH_EXPRS,
    _ARRAY_PREPEND_EXP,
    _FLATTEN_EXP,
    _LAG_LEAD_EXPRS,
    _LIST_AGGR_FLOAT_AGGS,
    _LIST_AGGR_PRESERVING_AGGS,
    _LIST_ALWAYS_FLOAT_EXPRS,
    _LIST_CTOR_ANON_NAMES,
    _LIST_ELEM_AGG_ANON_NAMES,
    _LIST_ELEM_AGG_EXPRS,
    _MAP_KEYS_EXP,
    _MODIFIER_WRAPPERS,
    _NUMERIC_RESULT_EXPRS,
    _ORDERED_SET_WITHIN_GROUP_EXPRS,
    _REDUCE_EXP,
    _SCOPE_TYPES,
    _UNARY_FLOAT_EXPRS,
    _ZERO_ARG_FLOAT_EXPRS,
    _candidate_rel_paths,
    _conditional_branches,
    _dtype_name,
    _dtype_scalar_kind,
    _dtype_struct_field_order,
    _dtype_struct_subpaths,
    _expr_args,
    _extract_bracket_string_key,
    _extract_col_parts,
    _extract_transform_lambda,
    _is_agg_boundary_node,
    _is_always_float_anon_name,
    _is_float_cast,
    _is_in_join_on,
    _is_list_always_float_anon_name,
    _is_scientific_float_literal,
    _iter_direct_child_queries,
    _iter_struct_field_exprs,
    _merge_all,
    _merge_kinds,
    _merge_subpath_maps,
    _pos_to_col_sets,
    _resolve_struct_expr_field,
    _unwrap_subquery,
)
from utils.sql import visible_cte_map


class _FloatTypeResolver:
    """Resolves scope metadata, relation sources, and expression/container float types."""

    def __init__(
        self,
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
        self.parsed_ast = parsed_ast
        self.extractor = extractor
        self.tid_floats = float_cols_by_tid or {}
        self.alias_floats = float_cols_by_alias or {}
        self.tid_all = all_cols_by_tid or {}
        self.alias_all = all_cols_by_alias or {}
        self.tid_non_num = non_numeric_cols_by_tid or {}
        self.alias_non_num = non_numeric_cols_by_alias or {}
        self.ord_tid = ordered_cols_by_tid or {}
        self.struct_orders_tid = struct_orders_by_tid or {}

        self.query_float_cols: t.Dict[int, t.Set[str]] = {}
        self.query_non_num_cols: t.Dict[int, t.Set[str]] = {}
        self.query_all_cols: t.Dict[int, t.Set[str]] = {}
        self.query_pos_cols: t.Dict[int, t.Optional[t.List[OrderedColInfo]]] = {}
        self.select_alias_floats: t.Dict[int, t.Set[str]] = {}
        self.select_alias_non_num: t.Dict[int, t.Set[str]] = {}
        self.select_alias_all: t.Dict[int, t.Set[str]] = {}
        self.subquery_float_cols: t.Dict[int, t.Set[str]] = {}
        self.subquery_non_num_cols: t.Dict[int, t.Set[str]] = {}
        self.subquery_all_cols: t.Dict[int, t.Set[str]] = {}
        self.subquery_pos_cols: t.Dict[int, t.Optional[t.List[OrderedColInfo]]] = {}
        self.cte_float_cols: t.Dict[int, t.Set[str]] = {}
        self.cte_non_num_cols: t.Dict[int, t.Set[str]] = {}
        self.cte_all_cols: t.Dict[int, t.Set[str]] = {}
        self.cte_pos_cols: t.Dict[int, t.Optional[t.List[OrderedColInfo]]] = {}
        self.subq_by_scope: t.Dict[t.Any, t.Dict[str, t.Set[str]]] = {}
        self.subq_nn_by_scope: t.Dict[t.Any, t.Dict[str, t.Set[str]]] = {}
        self.subq_all_by_scope: t.Dict[t.Any, t.Dict[str, t.Set[str]]] = {}
        self.resolved_nodes: t.Set[int] = set()
        self._expr_kind_cache: t.Dict[t.Tuple[int, t.Optional[int]], str] = {}
        self._expr_subpaths_cache: t.Dict[t.Tuple[int, t.Optional[int]], t.Tuple[t.Set[str], t.Set[str], t.Set[str]]] = {}
        self._rel_sources_cache: t.Dict[t.Tuple[int, t.Optional[str], t.Optional[int]], t.List[t.Tuple[t.Optional[exp.Table], t.Optional[str], t.Set[str], t.Set[str], t.Set[str], t.Optional[t.List[OrderedColInfo]]]]] = {}
        self._resolving_select_sources: t.Set[int] = set()
        self._cte_map_cache: t.Dict[int, t.Dict[str, exp.CTE]] = {}
        self._resolving_unnests: t.Set[int] = set()
        self._resolving_laterals: t.Set[int] = set()
        self._resolving_pivots: t.Set[int] = set()
        self._guarded_cmp_ids: t.Set[int] = set()
        self._has_lambdas: bool = True

    def _ordered_struct_fields_for_elem(
        self,
        arg_expr: exp.Expression,
        start_scope: t.Optional[exp.Expression],
    ) -> t.Optional[t.List[str]]:
        u = IcebergSQLParser.unwrap_parens(arg_expr)
        if isinstance(u, (exp.Cast, exp.TryCast)) and isinstance(u.to, exp.DataType):
            return _dtype_struct_field_order(u.to, unwrap_list=True)
        elem_exprs: t.Optional[t.List[exp.Expression]] = None
        if isinstance(u, (exp.Array, exp.List)):
            elem_exprs = list(u.expressions or ())
        elif isinstance(u, exp.Anonymous):
            fname = (u.name or "").upper()
            if fname in _LIST_CTOR_ANON_NAMES:
                elem_exprs = list(u.expressions or ())
            elif fname in _ARRAY_PASSTHROUGH_ANON_NAMES and u.expressions:
                return self._ordered_struct_fields_for_elem(u.expressions[0], start_scope)
        elif _ARRAY_PASSTHROUGH_EXPRS and isinstance(u, _ARRAY_PASSTHROUGH_EXPRS) and u.this is not None:
            return self._ordered_struct_fields_for_elem(u.this, start_scope)
        if elem_exprs is not None:
            for e in elem_exprs:
                eu = IcebergSQLParser.unwrap_parens(e)
                fields = _iter_struct_field_exprs(eu)
                if fields:
                    return [fn for fn, _ in fields]
            return None
        parts = _extract_col_parts(u)
        if parts and self.struct_orders_tid:
            parts_l = [p.lower() for p in parts]
            if len(parts_l) == 1 and isinstance(u, exp.Column) and self.extractor is not None:
                tbl = self.extractor.get_table_for_column(u)
                if tbl is not None and id(tbl) in self.struct_orders_tid:
                    found = self.struct_orders_tid[id(tbl)].get(f"{parts_l[0]}.[]")
                    if found:
                        return found
            curr = start_scope
            while curr is not None:
                if isinstance(curr, exp.Select):
                    for tbl_node, rel_alias, _, _, _, _ in self._direct_relation_sources(curr, None, ref_node=u):
                        if tbl_node is None or id(tbl_node) not in self.struct_orders_tid:
                            continue
                        orders = self.struct_orders_tid[id(tbl_node)]
                        target_parts = [*parts_l, "[]"]
                        qual_cands, _ = _candidate_rel_paths(target_parts, tbl_node, rel_alias)
                        for cand in [*qual_cands, ".".join(target_parts)]:
                            if cand in orders:
                                return orders[cand]
                curr = curr.parent.find_ancestor(*_SCOPE_TYPES) if curr.parent else None
        return None

    @staticmethod
    def _drop_pivot_col_meta(
        cname_l: str,
        cur_f: t.Set[str],
        cur_nn: t.Set[str],
        cur_a: t.Set[str],
        cur_pos: t.Optional[t.List[OrderedColInfo]],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str], t.Optional[t.List[OrderedColInfo]]]:
        pfx = f"{cname_l}."
        cur_f = {p for p in cur_f if p != cname_l and not p.startswith(pfx)}
        cur_nn = {p for p in cur_nn if p != cname_l and not p.startswith(pfx)}
        cur_a = {p for p in cur_a if p != cname_l and not p.startswith(pfx)}
        if cur_pos is not None:
            cur_pos = [entry for entry in cur_pos if entry[0] != cname_l]
        return cur_f, cur_nn, cur_a, cur_pos

    @classmethod
    def _record_pivot_col_meta(
        cls,
        cname_l: str,
        ckind: str,
        sub_f: t.Set[str],
        sub_nn: t.Set[str],
        sub_a: t.Set[str],
        cur_f: t.Set[str],
        cur_nn: t.Set[str],
        cur_a: t.Set[str],
        cur_pos: t.Optional[t.List[OrderedColInfo]],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str], t.Optional[t.List[OrderedColInfo]]]:
        cur_f, cur_nn, cur_a, cur_pos = cls._drop_pivot_col_meta(cname_l, cur_f, cur_nn, cur_a, cur_pos)
        cur_a.add(cname_l)
        if ckind == "float":
            cur_f.add(cname_l)
        elif ckind == "other":
            cur_nn.add(cname_l)
        for sp in sub_f:
            cur_f.add(f"{cname_l}.{sp}")
        for sp in sub_nn:
            cur_nn.add(f"{cname_l}.{sp}")
        for sp in sub_a:
            cur_a.add(f"{cname_l}.{sp}")
        if cur_pos is not None:
            cur_pos.append((cname_l, ckind, sub_f, sub_nn, sub_a))
        return cur_f, cur_nn, cur_a, cur_pos

    def _collect_unnest_source(
        self,
        src: exp.Expression,
        unnest_node: exp.Unnest,
        tbl_alias_node: t.Optional[exp.Expression],
        src_alias_l: t.Optional[str],
        sel: exp.Select,
    ) -> t.Optional[
        t.Tuple[
            t.Optional[exp.Expression],
            t.Optional[exp.Table],
            t.Optional[str],
            t.Set[str],
            t.Set[str],
            t.Set[str],
            t.Optional[t.List[OrderedColInfo]],
        ]
    ]:
        if id(unnest_node) in self._resolving_unnests:
            return None
        self._resolving_unnests.add(id(unnest_node))
        try:
            alias_cols = (
                [c.name.lower() for c in tbl_alias_node.columns if getattr(c, "name", None)]
                if isinstance(tbl_alias_node, exp.TableAlias) and tbl_alias_node.columns
                else []
            )
            u_exprs = unnest_node.expressions or ()
            u_pos: t.List[OrderedColInfo] = []
            for idx, arg_expr in enumerate(u_exprs):
                if idx < len(alias_cols):
                    cname = alias_cols[idx]
                elif (
                    isinstance(tbl_alias_node, exp.TableAlias)
                    and tbl_alias_node.name
                    and len(u_exprs) == 1
                ):
                    cname = tbl_alias_node.name.lower()
                else:
                    cname = "unnest"
                ekind, sf, snn, sa = self._unnest_elem_info(arg_expr, sel)
                u_pos.append((cname, ekind, sf, snn, sa))
            u_f, u_nn, u_all = _pos_to_col_sets(u_pos)
            return (src, None, src_alias_l, u_f, u_nn, u_all, u_pos)
        finally:
            self._resolving_unnests.discard(id(unnest_node))

    def _collect_lateral_generator_source(
        self,
        src: exp.Lateral,
        tbl_alias_node: t.Optional[exp.Expression],
        src_alias_l: t.Optional[str],
        sel: exp.Select,
    ) -> t.Optional[
        t.Tuple[
            t.Optional[exp.Expression],
            t.Optional[exp.Table],
            t.Optional[str],
            t.Set[str],
            t.Set[str],
            t.Set[str],
            t.Optional[t.List[OrderedColInfo]],
        ]
    ]:
        if id(src) in self._resolving_unnests:
            return None
        self._resolving_unnests.add(id(src))
        try:
            gen = src.this
            gen_arg = gen.expressions[0] if isinstance(gen, exp.Anonymous) and gen.expressions else gen.this
            alias_cols = (
                [c.name.lower() for c in tbl_alias_node.columns if getattr(c, "name", None)]
                if isinstance(tbl_alias_node, exp.TableAlias) and tbl_alias_node.columns
                else []
            )
            u_pos: t.List[OrderedColInfo] = []
            is_posexp = isinstance(gen, exp.Posexplode) or (
                isinstance(gen, exp.Anonymous) and (gen.name or "").upper() in ("POSEXPLODE", "POSEXPLODE_OUTER")
            )
            is_inline = isinstance(gen, exp.Inline) or (
                isinstance(gen, exp.Anonymous) and (gen.name or "").upper() in ("INLINE", "INLINE_OUTER")
            )
            if is_posexp:
                ekind, sf, snn, sa = (
                    self._unnest_elem_info(gen_arg, sel) if gen_arg is not None else ("other", set(), set(), set())
                )
                pos_col = alias_cols[0] if alias_cols else "pos"
                val_col = alias_cols[1] if len(alias_cols) >= 2 else "col"
                u_pos = [
                    (pos_col, "other", set(), set(), set()),
                    (val_col, ekind, sf, snn, sa),
                ]
            elif is_inline:
                _, sf, snn, sa = (
                    self._unnest_elem_info(gen_arg, sel) if gen_arg is not None else ("other", set(), set(), set())
                )
                raw_top_set = {p.split(".", 1)[0] for p in sa}
                ordered_top = (
                    self._ordered_struct_fields_for_elem(gen_arg, sel)
                    if gen_arg is not None
                    else None
                )
                if ordered_top:
                    seen_top = set(ordered_top)
                    top_fields = [f for f in ordered_top if f in raw_top_set] + sorted(raw_top_set - seen_top)
                else:
                    top_fields = sorted(raw_top_set)

                def _inline_entry(orig_fn: str, out_fn: str) -> OrderedColInfo:
                    fk = "float" if orig_fn in sf else ("other" if orig_fn in snn else "numeric")
                    pfx = f"{orig_fn}."
                    return (
                        out_fn,
                        fk,
                        {p[len(pfx):] for p in sf if p.startswith(pfx)},
                        {p[len(pfx):] for p in snn if p.startswith(pfx)},
                        {p[len(pfx):] for p in sa if p.startswith(pfx)},
                    )

                if alias_cols:
                    for idx_c, cname in enumerate(alias_cols):
                        if cname in sa:
                            u_pos.append(_inline_entry(cname, cname))
                        elif len(top_fields) == 1 and len(alias_cols) == 1:
                            u_pos.append(_inline_entry(top_fields[0], cname))
                        elif idx_c < len(top_fields):
                            u_pos.append(_inline_entry(top_fields[idx_c], cname))
                        else:
                            u_pos.append((cname, "other", set(), set(), set()))
                else:
                    for orig_fn in top_fields:
                        u_pos.append(_inline_entry(orig_fn, orig_fn))
            else:
                if len(alias_cols) == 2 and gen_arg is not None:
                    kk = self._container_key_kind(gen_arg, sel)
                    ekind, sf, snn, sa = self._unnest_elem_info(gen_arg, sel)
                    u_pos = [
                        (alias_cols[0], kk, set(), set(), set()),
                        (alias_cols[1], ekind, sf, snn, sa),
                    ]
                else:
                    ekind, sf, snn, sa = (
                        self._unnest_elem_info(gen_arg, sel) if gen_arg is not None else ("other", set(), set(), set())
                    )
                    cname = (
                        alias_cols[0]
                        if alias_cols
                        else (
                            tbl_alias_node.name.lower()
                            if isinstance(tbl_alias_node, exp.TableAlias) and tbl_alias_node.name
                            else "col"
                        )
                    )
                    u_pos = [(cname, ekind, sf, snn, sa)]
            u_f, u_nn, u_all = _pos_to_col_sets(u_pos)
            return (src, None, src_alias_l, u_f, u_nn, u_all, u_pos)
        finally:
            self._resolving_unnests.discard(id(src))

    def _apply_unpivot_transform(
        self,
        piv: exp.Pivot,
        in_nodes: t.List[exp.In],
        cur_f: t.Set[str],
        cur_nn: t.Set[str],
        cur_a: t.Set[str],
        cur_pos: t.Optional[t.List[OrderedColInfo]],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str], t.Optional[t.List[OrderedColInfo]]]:
        val_names = [
            (e.alias or e.name).lower()
            for e in (piv.expressions or ())
            if (isinstance(e, exp.Alias) and e.alias) or getattr(e, "name", None)
        ]
        consumed_cols: t.Set[str] = set()
        for_names: t.List[str] = []
        val_kinds: t.List[str] = ["null"] * len(val_names)
        val_sub_f: t.List[t.Set[str]] = [set() for _ in val_names]
        val_sub_nn: t.List[t.Set[str]] = [set() for _ in val_names]
        val_sub_a: t.List[t.Set[str]] = [set() for _ in val_names]
        val_inits: t.List[bool] = [False] * len(val_names)

        def _col_meta(cname_l: str) -> t.Tuple[str, t.Set[str], t.Set[str], t.Set[str]]:
            ckind = (
                "float" if cname_l in cur_f else ("other" if cname_l in cur_nn else ("numeric" if cname_l in cur_a else "other"))
            )
            pfx = f"{cname_l}."
            return (
                ckind,
                {p[len(pfx):] for p in cur_f if p.startswith(pfx)},
                {p[len(pfx):] for p in cur_nn if p.startswith(pfx)},
                {p[len(pfx):] for p in cur_a if p.startswith(pfx)},
            )

        for in_node in in_nodes:
            if getattr(in_node.this, "name", None):
                for_names.append(in_node.this.name.lower())
            for opt in (in_node.expressions or ()):
                opt_u = IcebergSQLParser.unwrap_parens(opt)
                items = list(opt_u.expressions) if isinstance(opt_u, exp.Tuple) else [opt_u]
                for idx, item in enumerate(items):
                    if idx >= len(val_names):
                        break
                    col_item = item
                    while isinstance(col_item, (exp.Alias, exp.PivotAlias)):
                        col_item = col_item.this
                    parts = _extract_col_parts(col_item)
                    if parts:
                        cname_l = parts[-1].lower()
                        consumed_cols.add(cname_l)
                        ek, sf, snn, sa = _col_meta(cname_l)
                        val_kinds[idx] = _merge_kinds(val_kinds[idx], ek)
                        val_sub_f[idx], val_sub_nn[idx], val_sub_a[idx] = _merge_subpath_maps(
                            val_sub_f[idx], val_sub_nn[idx], val_sub_a[idx],
                            sf, snn, sa, val_inits[idx],
                        )
                        val_inits[idx] = True

        for cname_l in consumed_cols:
            cur_f, cur_nn, cur_a, cur_pos = self._drop_pivot_col_meta(cname_l, cur_f, cur_nn, cur_a, cur_pos)
        for fn in for_names:
            cur_f, cur_nn, cur_a, cur_pos = self._record_pivot_col_meta(
                fn, "other", set(), set(), set(), cur_f, cur_nn, cur_a, cur_pos
            )
        for idx, vn in enumerate(val_names):
            vk = val_kinds[idx] if val_inits[idx] else "other"
            cur_f, cur_nn, cur_a, cur_pos = self._record_pivot_col_meta(
                vn, vk, val_sub_f[idx], val_sub_nn[idx], val_sub_a[idx], cur_f, cur_nn, cur_a, cur_pos
            )
        return cur_f, cur_nn, cur_a, cur_pos

    def _apply_pivot_transform(
        self,
        piv: exp.Pivot,
        in_nodes: t.List[exp.In],
        sel: exp.Select,
        cur_f: t.Set[str],
        cur_nn: t.Set[str],
        cur_a: t.Set[str],
        cur_pos: t.Optional[t.List[OrderedColInfo]],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str], t.Optional[t.List[OrderedColInfo]]]:
        self._resolving_pivots.add(id(piv))
        try:
            aggs = list(piv.expressions or ())
            piv_cols = [c.name.lower() for c in (piv.args.get("columns") or ()) if getattr(c, "name", None)]
            agg_metas: t.List[t.Tuple[str, t.Set[str], t.Set[str], t.Set[str]]] = []
            for agg in aggs:
                agg_expr = agg.this if isinstance(agg, exp.Alias) else agg
                agg_metas.append((
                    self._expr_type_kind(agg_expr, sel),
                    *self._expr_struct_subpaths(agg_expr, sel),
                ))
            single_agg_alias = (
                aggs[0].alias.lower()
                if len(aggs) == 1 and isinstance(aggs[0], exp.Alias) and aggs[0].alias
                else None
            )
            for in_node in in_nodes:
                if getattr(in_node.this, "name", None):
                    cur_f, cur_nn, cur_a, cur_pos = self._drop_pivot_col_meta(
                        in_node.this.name.lower(), cur_f, cur_nn, cur_a, cur_pos
                    )
            for idx, out_col in enumerate(piv_cols):
                if agg_metas:
                    akind, af, ann, aa = agg_metas[idx % len(agg_metas)]
                else:
                    akind, af, ann, aa = "other", set(), set(), set()
                target_col = (
                    f"{out_col}_{single_agg_alias}"
                    if single_agg_alias and not out_col.endswith(f"_{single_agg_alias}")
                    else out_col
                )
                cur_f, cur_nn, cur_a, cur_pos = self._record_pivot_col_meta(
                    target_col, akind, af, ann, aa, cur_f, cur_nn, cur_a, cur_pos
                )
            return cur_f, cur_nn, cur_a, cur_pos
        finally:
            self._resolving_pivots.discard(id(piv))

    def _direct_relation_sources(
        self,
        sel: exp.Select,
        rel_alias_lower: t.Optional[str],
        ref_node: t.Optional[exp.Expression] = None,
    ) -> t.List[
        t.Tuple[
            t.Optional[exp.Table],
            t.Optional[str],
            t.Set[str],
            t.Set[str],
            t.Set[str],
            t.Optional[t.List[OrderedColInfo]],
        ]
    ]:
        joins_list = sel.args.get("joins") or ()
        has_anti_semi = any((j.kind or "").upper() in ("ANTI", "SEMI") for j in joins_list)
        can_cache = (
            id(sel) not in self._resolving_select_sources
            and not self._resolving_unnests
            and not self._resolving_laterals
            and not self._resolving_pivots
        )
        cache_key: t.Optional[t.Tuple[int, t.Optional[str], t.Optional[int]]] = None
        if can_cache:
            cache_key = (id(sel), rel_alias_lower, id(ref_node) if (has_anti_semi and ref_node is not None) else None)
            cached = self._rel_sources_cache.get(cache_key)
            if cached is not None:
                return cached

        from_exp = sel.args.get("from_") or sel.args.get("from")
        sources: t.List[exp.Expression] = [from_exp.this] if isinstance(from_exp, exp.From) else []
        for j in joins_list:
            j_kind = (j.kind or "").upper()
            j_side = (j.side or "").upper()
            if j_kind in ("ANTI", "SEMI"):
                if _is_in_join_on(ref_node, j):
                    sources.append(j.this)
                    break
                if j_side == "RIGHT":
                    sources = [j.this]
            else:
                sources.append(j.this)
        sources.extend(sel.args.get("laterals") or ())
        matched: t.List[
            t.Tuple[
                t.Optional[exp.Expression],
                t.Optional[exp.Table],
                t.Optional[str],
                t.Set[str],
                t.Set[str],
                t.Set[str],
                t.Optional[t.List[OrderedColInfo]],
            ]
        ] = []
        for src in sources:
            tbl_alias_node = src.args.get("alias")
            if isinstance(src, exp.Lateral) and isinstance(src.this, exp.Unnest) and tbl_alias_node is None:
                tbl_alias_node = src.this.args.get("alias")
            src_alias_l = (
                tbl_alias_node.name.lower()
                if isinstance(tbl_alias_node, exp.TableAlias) and tbl_alias_node.name
                else (src.alias_or_name.lower() if src.alias_or_name else None)
            )
            if rel_alias_lower is not None and src_alias_l != rel_alias_lower:
                continue
            if isinstance(src, exp.Unnest) or (isinstance(src, exp.Lateral) and isinstance(src.this, exp.Unnest)):
                unnest_node = src if isinstance(src, exp.Unnest) else src.this
                entry = self._collect_unnest_source(src, unnest_node, tbl_alias_node, src_alias_l, sel)
                if entry is not None:
                    matched.append(entry)
            elif isinstance(src, exp.Lateral) and (
                isinstance(src.this, (exp.Explode, exp.Posexplode, exp.ExplodingGenerateSeries, exp.Inline))
                or (
                    isinstance(src.this, exp.Anonymous)
                    and (src.this.name or "").upper() in ("EXPLODE", "EXPLODE_OUTER", "POSEXPLODE", "POSEXPLODE_OUTER", "INLINE", "INLINE_OUTER")
                )
            ):
                entry = self._collect_lateral_generator_source(src, tbl_alias_node, src_alias_l, sel)
                if entry is not None:
                    matched.append(entry)
            elif isinstance(src, exp.Subquery) or (isinstance(src, exp.Lateral) and isinstance(src.this, exp.Subquery)):
                subq_node = src if isinstance(src, exp.Subquery) else src.this
                if id(subq_node) in self._resolving_laterals:
                    continue
                matched.append((
                    subq_node,
                    None,
                    src_alias_l,
                    self.subquery_float_cols.get(id(subq_node), set()),
                    self.subquery_non_num_cols.get(id(subq_node), set()),
                    self.subquery_all_cols.get(id(subq_node), set()),
                    self.subquery_pos_cols.get(id(subq_node)),
                ))
            elif isinstance(src, exp.Values):
                matched.append((
                    src,
                    None,
                    src_alias_l,
                    self.query_float_cols.get(id(src), set()),
                    self.query_non_num_cols.get(id(src), set()),
                    self.query_all_cols.get(id(src), set()),
                    self.query_pos_cols.get(id(src)),
                ))
            elif isinstance(src, exp.Table):
                if id(src) in self.tid_floats or id(src) in self.tid_all or id(src) in self.tid_non_num:
                    matched.append((
                        src,
                        src,
                        src_alias_l,
                        self.tid_floats.get(id(src), set()),
                        self.tid_non_num.get(id(src), set()),
                        self.tid_all.get(id(src), set()),
                        self.ord_tid.get(id(src)),
                    ))
                elif src_alias_l and (
                    src_alias_l in self.alias_floats or src_alias_l in self.alias_all or src_alias_l in self.alias_non_num
                ):
                    matched.append((
                        src,
                        src,
                        src_alias_l,
                        self.alias_floats.get(src_alias_l, set()),
                        self.alias_non_num.get(src_alias_l, set()),
                        self.alias_all.get(src_alias_l, set()),
                        None,
                    ))
                elif not src.db and not src.catalog and src.name:
                    cmap = self._cte_map_cache.get(id(sel))
                    if cmap is None:
                        cmap = visible_cte_map(src)
                        self._cte_map_cache[id(sel)] = cmap
                    cte_node = cmap.get(src.name.lower())
                    if cte_node is not None:
                        matched.append((
                            src,
                            src,
                            src_alias_l,
                            self.cte_float_cols.get(id(cte_node), set()),
                            self.cte_non_num_cols.get(id(cte_node), set()),
                            self.cte_all_cols.get(id(cte_node), set()),
                            self.cte_pos_cols.get(id(cte_node)),
                        ))
        # Apply PIVOT / UNPIVOT transformations attached to sources or to a single-source SELECT.
        if id(sel) in self._resolving_select_sources:
            return [
                (tbl_node, rel_alias, fset, nnset, aset, pos)
                for _, tbl_node, rel_alias, fset, nnset, aset, pos in matched
            ]
        transformed: t.List[
            t.Tuple[
                t.Optional[exp.Table],
                t.Optional[str],
                t.Set[str],
                t.Set[str],
                t.Set[str],
                t.Optional[t.List[OrderedColInfo]],
            ]
        ] = []
        sel_pivots = (sel.args.get("pivots") or ()) if len(matched) == 1 else ()
        for piv_owner, tbl_node, rel_alias, fset, nnset, aset, pos in matched:
            raw_pivots = list(piv_owner.args.get("pivots") or ()) if piv_owner is not None else []
            if not raw_pivots and sel_pivots:
                raw_pivots = list(sel_pivots)
            pivots = [
                p
                for p in raw_pivots
                if isinstance(p, exp.Pivot) and id(p) not in self._resolving_pivots
            ]
            if not pivots:
                transformed.append((tbl_node, rel_alias, fset, nnset, aset, pos))
                continue
            cur_f, cur_nn, cur_a = set(fset), set(nnset), set(aset)
            cur_pos = list(pos) if pos is not None else None
            cur_alias = rel_alias
            for piv in pivots:
                piv_alias = piv.args.get("alias")
                if isinstance(piv_alias, exp.TableAlias) and piv_alias.name:
                    cur_alias = piv_alias.name.lower()
                in_nodes = [f for f in (piv.args.get("fields") or ()) if isinstance(f, exp.In)]
                if piv.args.get("unpivot"):
                    cur_f, cur_nn, cur_a, cur_pos = self._apply_unpivot_transform(
                        piv, in_nodes, cur_f, cur_nn, cur_a, cur_pos
                    )
                else:
                    cur_f, cur_nn, cur_a, cur_pos = self._apply_pivot_transform(
                        piv, in_nodes, sel, cur_f, cur_nn, cur_a, cur_pos
                    )
            transformed.append((tbl_node, cur_alias, cur_f, cur_nn, cur_a, cur_pos))
        if cache_key is not None:
            self._rel_sources_cache[cache_key] = transformed
        return transformed

    def _is_having_select_alias_ref(self, node: exp.Expression, sel: exp.Select, name_lower: str) -> bool:
        if name_lower not in self.select_alias_all.get(id(sel), ()):
            return False
        having_exp = sel.args.get("having")
        if having_exp is None:
            return False
        if node.find_ancestor(exp.Having) is not having_exp or node.find_ancestor(*_SCOPE_TYPES) is not sel:
            return False
        curr = node.parent
        while curr is not None and curr is not having_exp:
            if _is_agg_boundary_node(curr):
                return False
            curr = curr.parent
        group_exp = sel.args.get("group")
        if isinstance(group_exp, exp.Group):
            for g_expr in group_exp.expressions:
                ug = IcebergSQLParser.unwrap_parens(g_expr)
                if isinstance(ug, exp.Column) and not isinstance(ug.this, exp.Star) and ug.name.lower() == name_lower:
                    return False
        return True

    def _col_kind_in_scope(self, node: exp.Expression, start_scope: t.Optional[exp.Expression]) -> str:
        parts = _extract_col_parts(node)
        if not parts:
            return "other"
        return self._col_kind_for_parts([p.lower() for p in parts], node, start_scope)

    def _resolve_lambda_param(
        self,
        name_lower: str,
        ref_node: t.Optional[exp.Expression],
        start_scope: t.Optional[exp.Expression],
    ) -> t.Optional[t.Tuple[str, t.Set[str], t.Set[str], t.Set[str]]]:
        if not self._has_lambdas or name_lower.startswith(("__nan_v", "__nan_p")):
            return None
        curr = ref_node.parent if ref_node is not None else None
        while curr is not None:
            if isinstance(curr, exp.Lambda):
                param_names = [
                    p.name.lower()
                    for p in (curr.expressions or ())
                    if isinstance(p, exp.Expression) and getattr(p, "name", None)
                ]
                if name_lower in param_names:
                    parent = curr.parent
                    arr_arg: t.Optional[exp.Expression] = None
                    hof_types = tuple(
                        c for c in (
                            getattr(exp, "ArrayFilter", None),
                            getattr(exp, "Transform", None),
                            getattr(exp, "Reduce", None),
                            exp.Filter,
                        )
                        if c is not None
                    )
                    is_reduce = False
                    if hof_types and isinstance(parent, hof_types):
                        arr_arg = parent.this
                        is_reduce = getattr(exp, "Reduce", None) is not None and isinstance(parent, exp.Reduce)
                    elif isinstance(parent, exp.Anonymous):
                        fname = (parent.name or "").upper()
                        if fname in (
                            "FILTER", "TRANSFORM", "LIST_FILTER", "LIST_TRANSFORM",
                            "ARRAY_FILTER", "ARRAY_TRANSFORM", "LIST_REDUCE", "REDUCE",
                        ) and parent.expressions:
                            arr_arg = parent.expressions[0]
                            is_reduce = fname in ("LIST_REDUCE", "REDUCE")
                    if arr_arg is not None:
                        outer_scope = parent.find_ancestor(*_SCOPE_TYPES) if parent is not None else start_scope
                        param_idx = param_names.index(name_lower)
                        if is_reduce and param_idx == 0 and len(param_names) > 1:
                            init_expr: t.Optional[exp.Expression] = None
                            if _REDUCE_EXP is not None and isinstance(parent, _REDUCE_EXP):
                                init_expr = parent.args.get("initial")
                            elif isinstance(parent, exp.Anonymous) and len(parent.expressions or ()) >= 3:
                                init_expr = (
                                    parent.expressions[1]
                                    if curr is parent.expressions[2]
                                    else parent.expressions[2]
                                )
                            elem_info = self._unnest_elem_info(arr_arg, outer_scope)
                            if init_expr is None:
                                return elem_info
                            init_kind = self._expr_type_kind(init_expr, outer_scope)
                            init_sf, init_snn, init_sa = self._expr_struct_subpaths(init_expr, outer_scope)
                            if init_kind == "float":
                                return "float", init_sf, init_snn, init_sa
                            if init_kind in ("numeric", "null") and elem_info[0] == "float":
                                return "float", init_sf | elem_info[1], init_snn, init_sa | elem_info[3]
                            return init_kind, init_sf, init_snn, init_sa
                        return self._unnest_elem_info(arr_arg, outer_scope)
                    return None
            curr = curr.parent
        return None

    def _col_kind_for_parts(
        self,
        parts_lower: t.List[str],
        node: t.Optional[exp.Expression],
        start_scope: t.Optional[exp.Expression],
    ) -> str:
        if not parts_lower:
            return "other"
        lam_info = self._resolve_lambda_param(parts_lower[0], node, start_scope)
        if lam_info is not None:
            ekind, sf, snn, sa = lam_info
            if len(parts_lower) == 1:
                return ekind
            sub_path = ".".join(parts_lower[1:])
            if sub_path in sf:
                return "float"
            if sub_path in snn:
                return "other"
            if sub_path in sa:
                return "numeric"
            return "other"
        if (
            len(parts_lower) == 1
            and node is not None
            and isinstance(start_scope, exp.Select)
            and self._is_having_select_alias_ref(node, start_scope, parts_lower[0])
        ):
            if parts_lower[0] in self.select_alias_floats.get(id(start_scope), ()):
                return "float"
            if parts_lower[0] in self.select_alias_non_num.get(id(start_scope), ()):
                return "other"
            return "numeric"

        if len(parts_lower) == 1 and isinstance(node, exp.Column) and self.extractor is not None:
            tbl = self.extractor.get_table_for_column(node)
            if tbl is not None and (id(tbl) in self.tid_floats or id(tbl) in self.tid_all or id(tbl) in self.tid_non_num):
                tbl_visible = True
                tbl_scope = tbl.find_ancestor(exp.Select)
                if tbl.args.get("pivots") or (
                    tbl_scope is not None
                    and (tbl_scope.args.get("pivots") or tbl_scope.args.get("laterals"))
                ):
                    tbl_visible = False
                if tbl_visible and tbl_scope is not None:
                    has_anti_semi = any(
                        (j.kind or "").upper() in ("ANTI", "SEMI")
                        for j in (tbl_scope.args.get("joins") or ())
                    )
                    if has_anti_semi:
                        visible_ids = {
                            id(tbl_node)
                            for tbl_node, _, _, _, _, _ in self._direct_relation_sources(tbl_scope, None, ref_node=node)
                            if tbl_node is not None
                        }
                        if id(tbl) not in visible_ids:
                            tbl_visible = False
                if tbl_visible:
                    if parts_lower[0] in self.tid_floats.get(id(tbl), ()):
                        return "float"
                    if parts_lower[0] in self.tid_non_num.get(id(tbl), ()):
                        return "other"
                    if parts_lower[0] in self.tid_all.get(id(tbl), ()):
                        return "numeric"

        curr = start_scope
        while True:
            sc_id = id(curr) if curr else "root"
            if isinstance(curr, exp.Select):
                rel_sources = self._direct_relation_sources(curr, None, ref_node=node)
                # Prioritize explicit relation-qualified matches over unprefixed struct fields
                if len(parts_lower) >= 2:
                    qual_float = False
                    qual_nn = False
                    qual_any = False
                    for tbl_node, rel_alias, fset, nnset, aset, _ in rel_sources:
                        qual_cands, _ = _candidate_rel_paths(parts_lower, tbl_node, rel_alias)
                        for cand in qual_cands:
                            if cand in fset:
                                qual_float = True
                            if cand in nnset:
                                qual_nn = True
                            if cand in aset or cand in fset or cand in nnset:
                                qual_any = True
                    if qual_float:
                        return "float"
                    if qual_nn:
                        return "other"
                    if qual_any:
                        return "numeric"

                unp_float = False
                unp_nn = False
                unp_any = False
                full_path = ".".join(parts_lower)
                for _, _, fset, nnset, aset, _ in rel_sources:
                    if full_path in fset:
                        unp_float = True
                    if full_path in nnset:
                        unp_nn = True
                    if full_path in aset or full_path in fset or full_path in nnset:
                        unp_any = True
                if unp_float:
                    return "float"
                if unp_nn:
                    return "other"
                if unp_any:
                    return "numeric"

                if full_path in self.select_alias_floats.get(id(curr), ()):
                    return "float"
                if full_path in self.select_alias_non_num.get(id(curr), ()):
                    return "other"
                if full_path in self.select_alias_all.get(id(curr), ()):
                    return "numeric"

            subq_qual_f = False
            subq_qual_nn = False
            subq_qual_any = False
            subq_unp_f = False
            subq_unp_nn = False
            subq_unp_any = False
            for alias_name, fset in self.subq_by_scope.get(sc_id, {}).items():
                nnset = self.subq_nn_by_scope.get(sc_id, {}).get(alias_name, ())
                aset = self.subq_all_by_scope.get(sc_id, {}).get(alias_name, ())
                qual_cands, full_cand = _candidate_rel_paths(parts_lower, None, alias_name)
                for cand in qual_cands:
                    if cand in fset:
                        subq_qual_f = True
                    if cand in nnset:
                        subq_qual_nn = True
                    if cand in aset or cand in fset or cand in nnset:
                        subq_qual_any = True
                if full_cand in fset:
                    subq_unp_f = True
                if full_cand in nnset:
                    subq_unp_nn = True
                if full_cand in aset or full_cand in fset or full_cand in nnset:
                    subq_unp_any = True
            if subq_qual_f:
                return "float"
            if subq_qual_nn:
                return "other"
            if subq_qual_any:
                return "numeric"
            if subq_unp_f:
                return "float"
            if subq_unp_nn:
                return "other"
            if subq_unp_any:
                return "numeric"

            if curr and curr.parent:
                curr = curr.parent.find_ancestor(*_SCOPE_TYPES)
            else:
                break

        if self.alias_floats or self.alias_non_num or self.alias_all:
            if len(parts_lower) >= 2:
                subpath = ".".join(parts_lower[1:])
                if subpath in self.alias_floats.get(parts_lower[0], ()):
                    return "float"
                if subpath in self.alias_non_num.get(parts_lower[0], ()):
                    return "other"
                if subpath in self.alias_all.get(parts_lower[0], ()):
                    return "numeric"
            full_path = ".".join(parts_lower)
            if any(full_path in cols for cols in self.alias_floats.values()):
                return "float"
            if any(full_path in cols for cols in self.alias_non_num.values()):
                return "other"
        return "other"

    def _is_float_col_in_scope(self, node: exp.Expression, start_scope: t.Optional[exp.Expression]) -> bool:
        return self._col_kind_in_scope(node, start_scope) == "float"

    def _expr_struct_subpaths(
        self,
        node: exp.Expression,
        start_scope: t.Optional[exp.Expression],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
        unwrapped = IcebergSQLParser.unwrap_parens(node)
        cache_key = (id(unwrapped), id(start_scope) if start_scope is not None else None)
        cached = self._expr_subpaths_cache.get(cache_key)
        if cached is not None:
            return cached
        res = self._compute_expr_struct_subpaths(unwrapped, start_scope)
        self._expr_subpaths_cache[cache_key] = res
        return res

    def _compute_expr_struct_subpaths(
        self,
        unwrapped: exp.Expression,
        start_scope: t.Optional[exp.Expression],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
        if isinstance(unwrapped, (exp.Cast, exp.TryCast)) and isinstance(unwrapped.to, exp.DataType):
            return _dtype_struct_subpaths(unwrapped.to)
        if isinstance(unwrapped, exp.Unnest) and unwrapped.expressions:
            _, sub_f, sub_nn, sub_a = self._unnest_elem_info(unwrapped.expressions[0], start_scope)
            return sub_f, sub_nn, sub_a
        field_pairs = _iter_struct_field_exprs(unwrapped)
        if field_pairs is not None:
            out_f: t.Set[str] = set()
            out_nn: t.Set[str] = set()
            out_a: t.Set[str] = set()
            for fname, val_expr in field_pairs:
                fk = self._expr_type_kind(val_expr, start_scope)
                out_a.add(fname)
                if fk == "float":
                    out_f.add(fname)
                elif fk == "other":
                    out_nn.add(fname)
                sf, snn, sa = self._expr_struct_subpaths(val_expr, start_scope)
                for sp in sf:
                    out_f.add(f"{fname}.{sp}")
                for sp in snn:
                    out_nn.add(f"{fname}.{sp}")
                for sp in sa:
                    out_a.add(f"{fname}.{sp}")
            return out_f, out_nn, out_a

        elem_exprs: t.Optional[t.List[exp.Expression]] = None
        if isinstance(unwrapped, (exp.Array, exp.List)):
            elem_exprs = list(unwrapped.expressions or ())
        elif isinstance(unwrapped, exp.ArrayAgg):
            inner = unwrapped.this
            while isinstance(inner, _MODIFIER_WRAPPERS):
                if inner.this is not None:
                    inner = inner.this
                elif inner.expressions:
                    elem_exprs = list(inner.expressions)
                    break
                else:
                    elem_exprs = []
                    break
            if elem_exprs is None and inner is not None:
                elem_exprs = [inner]
        elif (lam := _extract_transform_lambda(unwrapped)) is not None:
            elem_exprs = [lam.this] if lam.this is not None else []
        elif (pair := self._extract_array_append_pair(unwrapped, start_scope)) is not None:
            return self._append_elem_subpaths(pair[0], pair[1], start_scope)
        elif _FLATTEN_EXP is not None and isinstance(unwrapped, _FLATTEN_EXP) and unwrapped.this is not None:
            return self._flatten_subpaths(unwrapped.this, start_scope)
        elif isinstance(unwrapped, exp.Anonymous):
            fname = (unwrapped.name or "").upper()
            if fname in _LIST_CTOR_ANON_NAMES:
                elem_exprs = []
                for arg in (unwrapped.expressions or ()):
                    inner = arg
                    while isinstance(inner, _MODIFIER_WRAPPERS) and inner.this is not None:
                        inner = inner.this
                    if isinstance(inner, _MODIFIER_WRAPPERS) and not inner.this and inner.expressions:
                        elem_exprs.extend(inner.expressions)
                    else:
                        elem_exprs.append(inner)
            elif fname in ("LIST_CONCAT", "ARRAY_CONCAT"):
                acc_f, acc_nn, acc_a, inited = set(), set(), set(), False
                for arg in (unwrapped.expressions or ()):
                    sf, snn, sa = self._expr_struct_subpaths(arg, start_scope)
                    acc_f, acc_nn, acc_a = _merge_subpath_maps(acc_f, acc_nn, acc_a, sf, snn, sa, inited)
                    inited = True
                return acc_f, acc_nn, acc_a
            elif fname in ("FLATTEN", "LIST_FLATTEN") and unwrapped.expressions:
                return self._flatten_subpaths(unwrapped.expressions[0], start_scope)
            elif fname in _ARRAY_PASSTHROUGH_ANON_NAMES and unwrapped.expressions:
                return self._expr_struct_subpaths(unwrapped.expressions[0], start_scope)

        if elem_exprs is not None:
            ek = _merge_all(self._expr_type_kind(e, start_scope) for e in elem_exprs) if elem_exprs else "other"
            out_f, out_nn, out_a = set(), set(), {"[]"}
            if ek == "float":
                out_f.add("[]")
            elif ek == "other":
                out_nn.add("[]")
            ef, enn, ea, inited = set(), set(), set(), False
            for elem in elem_exprs:
                sf, snn, sa = self._expr_struct_subpaths(elem, start_scope)
                ef, enn, ea = _merge_subpath_maps(ef, enn, ea, sf, snn, sa, inited)
                inited = True
            for sp in ef:
                out_f.add(f"[].{sp}")
            for sp in enn:
                out_nn.add(f"[].{sp}")
            for sp in ea:
                out_a.add(f"[].{sp}")
            return out_f, out_nn, out_a

        if isinstance(unwrapped, (exp.VarMap, exp.Map)):
            keys = unwrapped.args.get("keys")
            vals = unwrapped.args.get("values")
            key_exprs = keys.expressions if isinstance(keys, exp.Array) else (keys if isinstance(keys, list) else [])
            val_exprs = vals.expressions if isinstance(vals, exp.Array) else (vals if isinstance(vals, list) else [])
            kk = _merge_all(self._expr_type_kind(e, start_scope) for e in key_exprs) if key_exprs else "other"
            vk = _merge_all(self._expr_type_kind(e, start_scope) for e in val_exprs) if val_exprs else "other"
            out_f, out_nn, out_a = set(), set(), {"[k]", "[]"}
            if kk == "float":
                out_f.add("[k]")
            elif kk == "other":
                out_nn.add("[k]")
            if vk == "float":
                out_f.add("[]")
            elif vk == "other":
                out_nn.add("[]")
            vf, vnn, va, inited = set(), set(), set(), False
            for ve in val_exprs:
                sf, snn, sa = self._expr_struct_subpaths(ve, start_scope)
                vf, vnn, va = _merge_subpath_maps(vf, vnn, va, sf, snn, sa, inited)
                inited = True
            for sp in vf:
                out_f.add(f"[].{sp}")
            for sp in vnn:
                out_nn.add(f"[].{sp}")
            for sp in va:
                out_a.add(f"[].{sp}")
            return out_f, out_nn, out_a

        if (branches := _conditional_branches(unwrapped)) is not None:
            acc_f, acc_nn, acc_a, inited = set(), set(), set(), False
            for b in branches:
                sf, snn, sa = self._expr_struct_subpaths(b, start_scope)
                acc_f, acc_nn, acc_a = _merge_subpath_maps(acc_f, acc_nn, acc_a, sf, snn, sa, inited)
                inited = True
            return acc_f, acc_nn, acc_a
        if isinstance(unwrapped, exp.ArrayConcat):
            acc_f, acc_nn, acc_a, inited = set(), set(), set(), False
            for a in (unwrapped.this, *(unwrapped.expressions or [])):
                if a is not None:
                    sf, snn, sa = self._expr_struct_subpaths(a, start_scope)
                    acc_f, acc_nn, acc_a = _merge_subpath_maps(acc_f, acc_nn, acc_a, sf, snn, sa, inited)
                    inited = True
            return acc_f, acc_nn, acc_a
        if isinstance(unwrapped, exp.Nullif) and unwrapped.this is not None:
            return self._expr_struct_subpaths(unwrapped.this, start_scope)
        if _ARRAY_PASSTHROUGH_EXPRS and isinstance(unwrapped, _ARRAY_PASSTHROUGH_EXPRS) and unwrapped.this is not None:
            return self._expr_struct_subpaths(unwrapped.this, start_scope)

        parts = _extract_col_parts(unwrapped)
        if not parts:
            return set(), set(), set()
        return self._subpaths_for_parts([p.lower() for p in parts], unwrapped, start_scope)

    def _subpaths_for_parts(
        self,
        parts_lower: t.List[str],
        ref_node: exp.Expression,
        start_scope: t.Optional[exp.Expression],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
        if not parts_lower:
            return set(), set(), set()
        lam_info = self._resolve_lambda_param(parts_lower[0], ref_node, start_scope)
        if lam_info is not None:
            _, sf, snn, sa = lam_info
            if len(parts_lower) == 1:
                return sf, snn, sa
            prefix = ".".join(parts_lower[1:]) + "."
            return (
                {p[len(prefix):] for p in sf if p.startswith(prefix)},
                {p[len(prefix):] for p in snn if p.startswith(prefix)},
                {p[len(prefix):] for p in sa if p.startswith(prefix)},
            )
        float_subpaths: t.Set[str] = set()
        nn_subpaths: t.Set[str] = set()
        all_subpaths: t.Set[str] = set()
        curr = start_scope
        while True:
            if isinstance(curr, exp.Select):
                rel_sources = self._direct_relation_sources(curr, None, ref_node=ref_node)
                matched_qual = False
                if len(parts_lower) >= 2:
                    for tbl_node, rel_alias, fset, nnset, aset, _ in rel_sources:
                        qual_cands, _ = _candidate_rel_paths(parts_lower, tbl_node, rel_alias)
                        for cand in qual_cands:
                            prefix = f"{cand}."
                            if any(p.startswith(prefix) for p in aset) or any(p.startswith(prefix) for p in fset):
                                matched_qual = True
                                for p in fset:
                                    if p.startswith(prefix):
                                        float_subpaths.add(p[len(prefix):])
                                for p in nnset:
                                    if p.startswith(prefix):
                                        nn_subpaths.add(p[len(prefix):])
                                for p in aset:
                                    if p.startswith(prefix):
                                        all_subpaths.add(p[len(prefix):])
                if not matched_qual:
                    cand = ".".join(parts_lower)
                    prefix = f"{cand}."
                    for _, _, fset, nnset, aset, _ in rel_sources:
                        for p in fset:
                            if p.startswith(prefix):
                                float_subpaths.add(p[len(prefix):])
                        for p in nnset:
                            if p.startswith(prefix):
                                nn_subpaths.add(p[len(prefix):])
                        for p in aset:
                            if p.startswith(prefix):
                                all_subpaths.add(p[len(prefix):])
                if float_subpaths or nn_subpaths or all_subpaths:
                    break
            if curr and curr.parent:
                curr = curr.parent.find_ancestor(*_SCOPE_TYPES)
            else:
                break
        return float_subpaths, nn_subpaths, all_subpaths

    def _extract_array_append_pair(
        self,
        node: exp.Expression,
        start_scope: t.Optional[exp.Expression],
    ) -> t.Optional[t.Tuple[exp.Expression, exp.Expression]]:
        if _ARRAY_APPEND_EXP is not None and isinstance(node, _ARRAY_APPEND_EXP):
            if node.this is not None and node.expression is not None:
                return node.this, node.expression
            return None
        if _ARRAY_INSERT_EXP is not None and isinstance(node, _ARRAY_INSERT_EXP):
            if node.this is not None and node.expression is not None:
                return node.this, node.expression
            return None
        if _ARRAY_PREPEND_EXP is not None and isinstance(node, _ARRAY_PREPEND_EXP):
            if node.this is not None and node.expression is not None:
                if self._container_element_kind(node.this, start_scope) != "other":
                    return node.this, node.expression
                return node.expression, node.this
            return None
        if isinstance(node, exp.Anonymous):
            fname = (node.name or "").upper()
            args = node.expressions or ()
            if len(args) >= 2:
                if fname in ("LIST_APPEND", "ARRAY_APPEND", "ARRAY_PREPEND"):
                    return args[0], args[1]
                if fname == "LIST_PREPEND":
                    return args[1], args[0]
        return None

    def _append_elem_subpaths(
        self,
        arr_expr: exp.Expression,
        elem_expr: exp.Expression,
        start_scope: t.Optional[exp.Expression],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
        arr_f, arr_nn, arr_a = self._expr_struct_subpaths(arr_expr, start_scope)
        ek = self._expr_type_kind(elem_expr, start_scope)
        esf, esnn, esa = self._expr_struct_subpaths(elem_expr, start_scope)
        el_f: t.Set[str] = {f"[].{sp}" for sp in esf}
        el_nn: t.Set[str] = {f"[].{sp}" for sp in esnn}
        el_a: t.Set[str] = {"[]", *(f"[].{sp}" for sp in esa)}
        if ek == "float":
            el_f.add("[]")
        elif ek == "other":
            el_nn.add("[]")
        return _merge_subpath_maps(arr_f, arr_nn, arr_a, el_f, el_nn, el_a, bool(arr_a or arr_f or arr_nn))

    def _flatten_subpaths(
        self,
        inner_expr: exp.Expression,
        start_scope: t.Optional[exp.Expression],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str]]:
        sf, snn, sa = self._expr_struct_subpaths(inner_expr, start_scope)
        return (
            {p[3:] for p in sf if p.startswith("[].")},
            {p[3:] for p in snn if p.startswith("[].")},
            {p[3:] for p in sa if p.startswith("[].")},
        )

    def _flatten_elem_kind(
        self,
        inner_expr: exp.Expression,
        start_scope: t.Optional[exp.Expression],
    ) -> str:
        f_sf, f_snn, f_sa = self._flatten_subpaths(inner_expr, start_scope)
        if "[]" in f_sf:
            return "float"
        if "[]" in f_snn:
            return "other"
        return "numeric" if "[]" in f_sa else "other"

    def _container_key_kind(
        self,
        container_expr: t.Optional[exp.Expression],
        start_scope: t.Optional[exp.Expression],
    ) -> str:
        if container_expr is None:
            return "null"
        base_u = IcebergSQLParser.unwrap_parens(container_expr)
        while isinstance(base_u, _MODIFIER_WRAPPERS) and base_u.this is not None:
            base_u = IcebergSQLParser.unwrap_parens(base_u.this)

        if isinstance(base_u, (exp.Cast, exp.TryCast)) and isinstance(base_u.to, exp.DataType):
            if _dtype_name(base_u.to) == "MAP" and (base_u.to.expressions or ()):
                kdt = base_u.to.expressions[0]
                if isinstance(kdt, exp.DataType):
                    return _dtype_scalar_kind(kdt)
            return "other"
        if isinstance(base_u, (exp.VarMap, exp.Map)):
            keys = base_u.args.get("keys")
            key_exprs = keys.expressions if isinstance(keys, exp.Array) else (keys if isinstance(keys, list) else None)
            if key_exprs is not None:
                return _merge_all(self._expr_type_kind(e, start_scope) for e in key_exprs)
            return "other"
        if (branches := _conditional_branches(base_u)) is not None:
            return _merge_all(self._container_key_kind(b, start_scope) for b in branches)
        if isinstance(base_u, exp.ArrayConcat):
            args = [base_u.this, *(base_u.expressions or [])]
            return _merge_all(self._container_key_kind(a, start_scope) for a in args if a is not None)
        if isinstance(base_u, exp.Nullif):
            return self._container_key_kind(base_u.this, start_scope)
        parts = _extract_col_parts(base_u)
        if parts is not None:
            sc = start_scope if start_scope is not None else base_u.find_ancestor(*_SCOPE_TYPES)
            return self._col_kind_for_parts([*(p.lower() for p in parts), "[k]"], base_u, sc)
        return "other"

    def _container_element_kind(
        self,
        container_expr: t.Optional[exp.Expression],
        start_scope: t.Optional[exp.Expression],
    ) -> str:
        if container_expr is None:
            return "null"
        base_u = IcebergSQLParser.unwrap_parens(container_expr)
        while isinstance(base_u, _MODIFIER_WRAPPERS) and base_u.this is not None:
            base_u = IcebergSQLParser.unwrap_parens(base_u.this)

        if isinstance(base_u, (exp.Cast, exp.TryCast)) and isinstance(base_u.to, exp.DataType):
            t_name = _dtype_name(base_u.to)
            exprs = base_u.to.expressions or ()
            if t_name in ("ARRAY", "LIST") and len(exprs) >= 1 and isinstance(exprs[0], exp.DataType):
                return _dtype_scalar_kind(exprs[0])
            if t_name == "MAP" and len(exprs) >= 2 and isinstance(exprs[1], exp.DataType):
                return _dtype_scalar_kind(exprs[1])
            return "other"
        if isinstance(base_u, (exp.Array, exp.List)):
            return _merge_all(self._expr_type_kind(e, start_scope) for e in base_u.expressions)
        if isinstance(base_u, exp.ArrayAgg):
            inner = base_u.this
            while isinstance(inner, _MODIFIER_WRAPPERS):
                if inner.this is not None:
                    inner = inner.this
                elif inner.expressions:
                    return _merge_all(self._expr_type_kind(e, start_scope) for e in inner.expressions)
                else:
                    return "other"
            return self._expr_type_kind(inner, start_scope)
        if isinstance(base_u, (exp.VarMap, exp.Map)):
            vals = base_u.args.get("values")
            val_exprs = vals.expressions if isinstance(vals, exp.Array) else (vals if isinstance(vals, list) else None)
            if val_exprs is not None:
                return _merge_all(self._expr_type_kind(e, start_scope) for e in val_exprs)
            return "other"
        if (branches := _conditional_branches(base_u)) is not None:
            return _merge_all(self._container_element_kind(b, start_scope) for b in branches)
        if isinstance(base_u, exp.ArrayConcat):
            args = [base_u.this, *(base_u.expressions or [])]
            return _merge_all(self._container_element_kind(a, start_scope) for a in args if a is not None)
        if isinstance(base_u, exp.Nullif):
            return self._container_element_kind(base_u.this, start_scope)
        if isinstance(base_u, exp.Bracket) and any(isinstance(e, exp.Slice) for e in (base_u.expressions or ())):
            return self._container_element_kind(base_u.this, start_scope)
        if _ARRAY_PASSTHROUGH_EXPRS and isinstance(base_u, _ARRAY_PASSTHROUGH_EXPRS):
            return self._container_element_kind(base_u.this, start_scope)
        if _MAP_KEYS_EXP is not None and isinstance(base_u, _MAP_KEYS_EXP):
            return self._container_key_kind(base_u.this, start_scope)
        if (lam := _extract_transform_lambda(base_u)) is not None:
            return self._expr_type_kind(lam.this, start_scope)
        if (pair := self._extract_array_append_pair(base_u, start_scope)) is not None:
            return _merge_kinds(
                self._container_element_kind(pair[0], start_scope),
                self._expr_type_kind(pair[1], start_scope),
            )
        if _FLATTEN_EXP is not None and isinstance(base_u, _FLATTEN_EXP) and base_u.this is not None:
            return self._flatten_elem_kind(base_u.this, start_scope)
        if isinstance(base_u, exp.Anonymous):
            fname = (base_u.name or "").upper()
            if fname in _LIST_CTOR_ANON_NAMES:
                elems: t.List[exp.Expression] = []
                for arg in (base_u.expressions or ()):
                    inner = arg
                    while isinstance(inner, _MODIFIER_WRAPPERS) and inner.this is not None:
                        inner = inner.this
                    if isinstance(inner, _MODIFIER_WRAPPERS) and not inner.this and inner.expressions:
                        elems.extend(inner.expressions)
                    else:
                        elems.append(inner)
                return _merge_all(self._expr_type_kind(e, start_scope) for e in elems)
            if fname in ("LIST_CONCAT", "ARRAY_CONCAT"):
                return _merge_all(self._container_element_kind(e, start_scope) for e in (base_u.expressions or ()))
            if fname in ("FLATTEN", "LIST_FLATTEN") and base_u.expressions:
                return self._flatten_elem_kind(base_u.expressions[0], start_scope)
            if fname in _ARRAY_PASSTHROUGH_ANON_NAMES and base_u.expressions:
                return self._container_element_kind(base_u.expressions[0], start_scope)
            if fname in ("MAP_EXTRACT", "MAP_VALUES") and base_u.expressions:
                return self._container_element_kind(base_u.expressions[0], start_scope)
            if fname == "MAP_KEYS" and base_u.expressions:
                return self._container_key_kind(base_u.expressions[0], start_scope)
        parts = _extract_col_parts(base_u)
        if parts is not None:
            sc = start_scope if start_scope is not None else base_u.find_ancestor(*_SCOPE_TYPES)
            return self._col_kind_for_parts([*(p.lower() for p in parts), "[]"], base_u, sc)
        return "other"

    def _unnest_elem_info(
        self,
        arg_expr: exp.Expression,
        scope: t.Optional[exp.Expression],
    ) -> t.Tuple[str, t.Set[str], t.Set[str], t.Set[str]]:
        ekind = self._container_element_kind(arg_expr, scope)
        parts = _extract_col_parts(arg_expr)
        if parts is not None:
            sub_f, sub_nn, sub_a = self._subpaths_for_parts([*(p.lower() for p in parts), "[]"], arg_expr, scope)
        else:
            raw_f, raw_nn, raw_a = self._expr_struct_subpaths(arg_expr, scope)
            sub_f = {p[3:] for p in raw_f if p.startswith("[].")}
            sub_nn = {p[3:] for p in raw_nn if p.startswith("[].")}
            sub_a = {p[3:] for p in raw_a if p.startswith("[].")}
        return ekind, sub_f, sub_nn, sub_a

    def _resolve_expr_subpath_kind(
        self,
        node: t.Union[exp.Dot, exp.Bracket],
        start_scope: t.Optional[exp.Expression],
    ) -> str:
        segs: t.List[t.Tuple[str, ...]] = []
        curr: t.Optional[exp.Expression] = node
        while isinstance(curr, (exp.Dot, exp.Bracket)):
            if isinstance(curr, exp.Dot):
                if not isinstance(curr.expression, (exp.Identifier, exp.Column)):
                    return "other"
                segs.append((curr.expression.name.lower(),))
            elif any(isinstance(e, exp.Slice) for e in (curr.expressions or ())):
                return "other"
            else:
                str_key = _extract_bracket_string_key(curr)
                segs.append((str_key.lower(), "[]") if str_key is not None else ("[]",))
            curr = IcebergSQLParser.unwrap_parens(curr.this) if curr.this is not None else None
        if curr is None or not segs:
            return "other"
        segs.reverse()
        sf, snn, sa = self._expr_struct_subpaths(curr, start_scope)
        if not sa:
            return "other"
        cands = [""]
        for choices in segs:
            cands = [f"{p}.{c}" if p else c for p in cands for c in choices]
        for cand in cands:
            if cand in sf:
                return "float"
        for cand in cands:
            if cand in snn:
                return "other"
            if cand in sa:
                return "numeric"
        return "other"

    def _list_aggr_result_kind(
        self,
        node: exp.Anonymous,
        start_scope: t.Optional[exp.Expression],
    ) -> str:
        args = node.expressions or ()
        if len(args) < 2:
            return "other"
        lit = IcebergSQLParser.unwrap_parens(args[1])
        if not (isinstance(lit, exp.Literal) and lit.is_string):
            return "other"
        agg_name = str(lit.this).strip().upper()
        ek = self._container_element_kind(args[0], start_scope)
        if agg_name in _LIST_AGGR_FLOAT_AGGS or agg_name.startswith(("STDDEV", "VARIANCE", "VAR_")):
            return "float" if ek in ("float", "numeric", "null") else "other"
        if agg_name in _LIST_AGGR_PRESERVING_AGGS:
            return ek
        return "other"

    def _expr_type_kind(
        self,
        node: t.Optional[exp.Expression],
        start_scope: t.Optional[exp.Expression] = None,
    ) -> str:
        if node is None:
            return "null"
        unwrapped = IcebergSQLParser.unwrap_parens(node)
        cache_key = (id(unwrapped), id(start_scope) if start_scope is not None else None)
        cached = self._expr_kind_cache.get(cache_key)
        if cached is not None:
            return cached
        kind = self._compute_expr_type_kind(unwrapped, start_scope)
        self._expr_kind_cache[cache_key] = kind
        return kind

    def _compute_expr_type_kind(
        self,
        unwrapped: exp.Expression,
        start_scope: t.Optional[exp.Expression] = None,
    ) -> str:
        if isinstance(unwrapped, exp.Null):
            return "null"
        if isinstance(unwrapped, exp.Alias):
            return self._expr_type_kind(unwrapped.this, start_scope)
        if isinstance(unwrapped, exp.Try):
            return self._expr_type_kind(unwrapped.this, start_scope)
        if _ZERO_ARG_FLOAT_EXPRS and isinstance(unwrapped, _ZERO_ARG_FLOAT_EXPRS):
            return "float"
        if _NUMERIC_RESULT_EXPRS and isinstance(unwrapped, _NUMERIC_RESULT_EXPRS):
            return "numeric"
        if _is_float_cast(unwrapped) or _is_scientific_float_literal(unwrapped):
            return "float"
        if isinstance(unwrapped, (exp.Cast, exp.TryCast)) and isinstance(unwrapped.to, exp.DataType):
            return _dtype_scalar_kind(unwrapped.to)
        if isinstance(unwrapped, exp.Boolean):
            return "other"
        if isinstance(unwrapped, exp.Literal):
            return "other" if unwrapped.is_string else "numeric"
        if isinstance(unwrapped, exp.Neg) and isinstance(IcebergSQLParser.unwrap_parens(unwrapped.this), exp.Literal):
            lit = IcebergSQLParser.unwrap_parens(unwrapped.this)
            return "other" if lit.is_string else "numeric"
        if isinstance(unwrapped, exp.Identifier):
            sc = start_scope if start_scope is not None else unwrapped.find_ancestor(*_SCOPE_TYPES)
            lam_info = self._resolve_lambda_param(unwrapped.name.lower(), unwrapped, sc)
            if lam_info is not None:
                return lam_info[0]
            return "other"
        if isinstance(unwrapped, (exp.Column, exp.Dot)):
            if isinstance(unwrapped, exp.Dot):
                resolved_struct_field = _resolve_struct_expr_field(unwrapped)
                if resolved_struct_field is not None:
                    return self._expr_type_kind(resolved_struct_field, start_scope)
            sc = start_scope if start_scope is not None else unwrapped.find_ancestor(*_SCOPE_TYPES)
            if isinstance(unwrapped, exp.Dot) and unwrapped.find(exp.Bracket) is not None:
                struct_parts = _extract_col_parts(unwrapped, bracket_str_as_field=True)
                if struct_parts is not None:
                    struct_kind = self._col_kind_for_parts([p.lower() for p in struct_parts], unwrapped, sc)
                    if struct_kind == "float":
                        return "float"
                    dot_kind = self._col_kind_in_scope(unwrapped, sc)
                    return dot_kind if dot_kind != "other" else struct_kind
            dot_kind = self._col_kind_in_scope(unwrapped, sc)
            if dot_kind != "other" or isinstance(unwrapped, exp.Column):
                return dot_kind
            return self._resolve_expr_subpath_kind(unwrapped, sc)
        if isinstance(unwrapped, exp.Unnest):
            if unwrapped.expressions:
                return self._unnest_elem_info(unwrapped.expressions[0], start_scope)[0]
            return "other"
        if isinstance(unwrapped, exp.Bracket):
            if any(isinstance(e, exp.Slice) for e in (unwrapped.expressions or ())):
                return "other"
            sc = start_scope if start_scope is not None else unwrapped.find_ancestor(*_SCOPE_TYPES)
            if _extract_bracket_string_key(unwrapped) is not None:
                resolved_struct_field = _resolve_struct_expr_field(unwrapped)
                if resolved_struct_field is not None:
                    return self._expr_type_kind(resolved_struct_field, start_scope)
                struct_parts = _extract_col_parts(unwrapped, bracket_str_as_field=True)
                if struct_parts is not None:
                    struct_kind = self._col_kind_for_parts([p.lower() for p in struct_parts], unwrapped, sc)
                    if struct_kind == "float":
                        return "float"
                    elem_kind = self._container_element_kind(unwrapped.this, start_scope)
                    return elem_kind if elem_kind != "other" else struct_kind
                sub_kind = self._resolve_expr_subpath_kind(unwrapped, sc)
                if sub_kind != "other":
                    return sub_kind
            return self._container_element_kind(unwrapped.this, start_scope)
        if isinstance(unwrapped, (exp.Subquery, exp.Select, exp.SetOperation, exp.Values)):
            q_f, q_nn, q_all, pos = self._get_query_meta(unwrapped)
            if pos:
                return pos[0][1]
            top_all = {c for c in q_all if "." not in c}
            if len(top_all) == 1:
                col0 = next(iter(top_all))
                if col0 in q_f:
                    return "float"
                if col0 in q_nn:
                    return "other"
                return "numeric"
            top_f = {c for c in q_f if "." not in c}
            if top_f:
                return "float"
            return "other"
        if isinstance(unwrapped, exp.WithinGroup):
            wg_this = IcebergSQLParser.unwrap_parens(unwrapped.this)
            is_ordered_set = isinstance(wg_this, _ORDERED_SET_WITHIN_GROUP_EXPRS) or (
                isinstance(wg_this, exp.Anonymous)
                and (wg_this.name or "").upper().startswith(("QUANTILE", "PERCENTILE", "MODE"))
            )
            order_exp = unwrapped.expression
            if is_ordered_set and isinstance(order_exp, exp.Order) and order_exp.expressions:
                kinds = [
                    self._expr_type_kind(o.this if isinstance(o, exp.Ordered) else o, start_scope)
                    for o in order_exp.expressions
                ]
                res = kinds[0]
                for ek in kinds[1:]:
                    res = _merge_kinds(res, ek)
                return res
            return self._expr_type_kind(unwrapped.this, start_scope)
        if _ALWAYS_FLOAT_EXPRS and isinstance(unwrapped, _ALWAYS_FLOAT_EXPRS):
            args = _expr_args(unwrapped)
            if args and all(self._expr_type_kind(a, start_scope) in ("float", "numeric", "null") for a in args):
                return "float"
            return "other"
        if _LIST_ALWAYS_FLOAT_EXPRS and isinstance(unwrapped, _LIST_ALWAYS_FLOAT_EXPRS):
            args = _expr_args(unwrapped)
            if args and all(
                self._container_element_kind(a, start_scope) in ("float", "numeric", "null")
                for a in args
            ):
                return "float"
            return "other"
        if isinstance(unwrapped, _UNARY_FLOAT_EXPRS):
            return self._expr_type_kind(unwrapped.this, start_scope)
        if _LAG_LEAD_EXPRS and isinstance(unwrapped, _LAG_LEAD_EXPRS):
            kinds = [self._expr_type_kind(unwrapped.this, start_scope)]
            if unwrapped.args.get("default") is not None:
                kinds.append(self._expr_type_kind(unwrapped.args.get("default"), start_scope))
            k = kinds[0]
            for extra_k in kinds[1:]:
                k = _merge_kinds(k, extra_k)
            return k
        if _LIST_ELEM_AGG_EXPRS and isinstance(unwrapped, _LIST_ELEM_AGG_EXPRS):
            return self._container_element_kind(unwrapped.this, start_scope)
        if _REDUCE_EXP is not None and isinstance(unwrapped, _REDUCE_EXP):
            fin = unwrapped.args.get("finish")
            merge = unwrapped.args.get("merge")
            if isinstance(fin, exp.Lambda) and fin.this is not None:
                return self._expr_type_kind(fin.this, start_scope)
            if isinstance(merge, exp.Lambda) and merge.this is not None:
                return self._expr_type_kind(merge.this, start_scope)
            return self._container_element_kind(unwrapped.this, start_scope)
        if isinstance(unwrapped, exp.Anonymous):
            fname = (unwrapped.name or "").upper()
            if fname in ("LIST_REDUCE", "REDUCE"):
                lam = next((a for a in (unwrapped.expressions or ()) if isinstance(a, exp.Lambda)), None)
                if isinstance(lam, exp.Lambda) and lam.this is not None:
                    return self._expr_type_kind(lam.this, start_scope)
                if unwrapped.expressions:
                    return self._container_element_kind(unwrapped.expressions[0], start_scope)
                return "other"
            if fname in ("LIST_EXTRACT", "ARRAY_EXTRACT", "ELEMENT_AT", "MAP_EXTRACT_VALUE"):
                if unwrapped.expressions:
                    return self._container_element_kind(unwrapped.expressions[0], start_scope)
                return "other"
            if fname in _LIST_ELEM_AGG_ANON_NAMES:
                if unwrapped.expressions:
                    return self._container_element_kind(unwrapped.expressions[0], start_scope)
                return "other"
            if fname in ("LIST_AGGR", "LIST_AGGREGATE", "ARRAY_AGGREGATE"):
                return self._list_aggr_result_kind(unwrapped, start_scope)
            if _is_list_always_float_anon_name(fname):
                if unwrapped.expressions and all(
                    self._container_element_kind(arg, start_scope) in ("float", "numeric", "null")
                    for arg in unwrapped.expressions
                ):
                    return "float"
                return "other"
            if _is_always_float_anon_name(fname):
                if unwrapped.expressions and all(
                    self._expr_type_kind(arg, start_scope) in ("float", "numeric", "null")
                    for arg in unwrapped.expressions
                ):
                    return "float"
                return "other"
            if fname.startswith((
                "MEDIAN", "QUANTILE", "PERCENTILE", "ARG_MAX", "ARG_MIN", "ARGMAX", "ARGMIN", "MIN_BY", "MAX_BY"
            )) or fname in (
                "FLOOR", "CEIL", "CEILING", "TRUNC", "TRUNCATE",
                "MODE", "FIRST_VALUE", "LAST_VALUE", "NTH_VALUE", "LAG", "LEAD",
            ):
                if not unwrapped.expressions:
                    return "other"
                base_k = self._expr_type_kind(unwrapped.expressions[0], start_scope)
                if fname in ("LAG", "LEAD") and len(unwrapped.expressions) >= 3:
                    return _merge_kinds(base_k, self._expr_type_kind(unwrapped.expressions[2], start_scope))
                return base_k
            return "other"
        if isinstance(unwrapped, (exp.Least, exp.Greatest)):
            args = [unwrapped.this, *(unwrapped.expressions or [])]
            return _merge_all(self._expr_type_kind(a, start_scope) for a in args if a is not None)
        if (branches := _conditional_branches(unwrapped)) is not None:
            return _merge_all(self._expr_type_kind(b, start_scope) for b in branches)
        if isinstance(unwrapped, exp.Nullif):
            return self._expr_type_kind(unwrapped.this, start_scope)
        if isinstance(unwrapped, (exp.Div, exp.SafeDivide)):
            left_expr = unwrapped.left if isinstance(unwrapped, exp.Div) else unwrapped.this
            right_expr = unwrapped.right if isinstance(unwrapped, exp.Div) else unwrapped.expression
            lk = self._expr_type_kind(left_expr, start_scope)
            rk = self._expr_type_kind(right_expr, start_scope)
            if lk in ("float", "numeric", "null") and rk in ("float", "numeric", "null"):
                return "float"
            return "other"
        if isinstance(unwrapped, (exp.Add, exp.Sub, exp.Mul, exp.Mod, exp.IntDiv)):
            lk = self._expr_type_kind(unwrapped.left, start_scope)
            rk = self._expr_type_kind(unwrapped.right, start_scope)
            if lk == "other" or rk == "other":
                return "other"
            if lk == "float" or rk == "float":
                return "float"
            return "numeric"
        return "other"

    def _is_float_expr(self, node: t.Optional[exp.Expression], start_scope: t.Optional[exp.Expression] = None) -> bool:
        return self._expr_type_kind(node, start_scope) == "float"

    def _get_query_meta(
        self,
        qnode: t.Optional[exp.Expression],
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str], t.Optional[t.List[OrderedColInfo]]]:
        if qnode is None:
            return set(), set(), set(), None
        qid = id(qnode)
        if isinstance(qnode, exp.Subquery):
            if qid in self.subquery_all_cols or qid in self.subquery_float_cols or qid in self.subquery_non_num_cols:
                return (
                    self.subquery_float_cols.get(qid, set()),
                    self.subquery_non_num_cols.get(qid, set()),
                    self.subquery_all_cols.get(qid, set()),
                    self.subquery_pos_cols.get(qid),
                )
            inner = _unwrap_subquery(qnode)
            qid = id(inner)
        return (
            self.query_float_cols.get(qid, set()),
            self.query_non_num_cols.get(qid, set()),
            self.query_all_cols.get(qid, set()),
            self.query_pos_cols.get(qid),
        )

    def _resolve_values(self, node: exp.Values) -> None:
        for child_q in _iter_direct_child_queries(node):
            self._resolve_query_node(child_q)
        col_kinds: t.List[str] = []
        col_sub_f: t.List[t.Set[str]] = []
        col_sub_nn: t.List[t.Set[str]] = []
        col_sub_a: t.List[t.Set[str]] = []
        val_scope = node.find_ancestor(*_SCOPE_TYPES)
        for row_expr in node.expressions:
            elems = row_expr.expressions if isinstance(row_expr, exp.Tuple) else [row_expr]
            for idx, elem in enumerate(elems):
                ek = self._expr_type_kind(elem, val_scope)
                sf, snn, sa = self._expr_struct_subpaths(elem, val_scope)
                if idx < len(col_kinds):
                    col_kinds[idx] = _merge_kinds(col_kinds[idx], ek)
                    col_sub_f[idx], col_sub_nn[idx], col_sub_a[idx] = _merge_subpath_maps(
                        col_sub_f[idx], col_sub_nn[idx], col_sub_a[idx], sf, snn, sa, True
                    )
                else:
                    col_kinds.append(ek)
                    col_sub_f.append(sf)
                    col_sub_nn.append(snn)
                    col_sub_a.append(sa)
        alias_node = node.args.get("alias")
        alias_cols = alias_node.columns if isinstance(alias_node, exp.TableAlias) and alias_node.columns else []
        pos_list: t.List[OrderedColInfo] = [
            (
                alias_cols[i].name.lower() if i < len(alias_cols) and alias_cols[i].name else f"col{i}",
                k,
                col_sub_f[i],
                col_sub_nn[i],
                col_sub_a[i],
            )
            for i, k in enumerate(col_kinds)
        ]
        self.query_pos_cols[id(node)] = pos_list
        out_f, out_nn, out_a = _pos_to_col_sets(pos_list)
        self.query_float_cols[id(node)] = out_f
        self.query_non_num_cols[id(node)] = out_nn
        self.query_all_cols[id(node)] = out_a

    def _store_cte_meta(
        self,
        node: exp.CTE,
        inner_node: exp.Expression,
    ) -> t.Tuple[t.Set[str], t.Set[str], t.Set[str], t.Optional[t.List[OrderedColInfo]]]:
        inner_f, inner_nn, inner_all, inner_pos = self._get_query_meta(inner_node)
        out_set = set(inner_f)
        out_nn = set(inner_nn)
        out_all = set(inner_all)
        out_pos = list(inner_pos) if inner_pos is not None else None
        alias_node = node.args.get("alias")
        if isinstance(alias_node, exp.TableAlias) and alias_node.columns:
            if inner_pos is not None and len(alias_node.columns) == len(inner_pos):
                out_pos = [
                    (col_id.name.lower() if col_id.name else None, kind, sub_f, sub_nn, sub_a)
                    for col_id, (_, kind, sub_f, sub_nn, sub_a) in zip(alias_node.columns, inner_pos)
                ]
                out_set, out_nn, out_all = _pos_to_col_sets(out_pos)
            elif isinstance(node.this, exp.Values):
                out_all = {col_id.name.lower() for col_id in alias_node.columns if col_id.name}
        self.cte_float_cols[id(node)] = out_set
        self.cte_non_num_cols[id(node)] = out_nn
        self.cte_all_cols[id(node)] = out_all
        self.cte_pos_cols[id(node)] = out_pos
        return out_set, out_nn, out_all, out_pos

    def _resolve_cte(self, node: exp.CTE) -> None:
        is_recursive = (
            isinstance(node.parent, exp.With)
            and bool(node.parent.args.get("recursive"))
            and isinstance(node.this, exp.SetOperation)
        )
        if not is_recursive:
            self._resolve_query_node(node.this)
            self._store_cte_meta(node, node.this)
            return

        # Seed CTE metadata from the non-recursive anchor branch before resolving the recursive branch
        anchor = node.this.left
        self._resolve_query_node(anchor)
        prev_sets = self._store_cte_meta(node, anchor)[:3]
        self._expr_kind_cache.clear()
        self._expr_subpaths_cache.clear()
        self._rel_sources_cache.clear()
        self._resolve_query_node(node.this)
        cur_sets = self._store_cte_meta(node, node.this)[:3]
        if cur_sets != prev_sets:
            # Re-resolve recursive branch once if UNION widened any column type
            self._expr_kind_cache.clear()
            self._expr_subpaths_cache.clear()
            self._rel_sources_cache.clear()
            self.resolved_nodes.discard(id(node.this))
            self.resolved_nodes.discard(id(node.this.right))
            self._resolve_query_node(node.this)
            self._store_cte_meta(node, node.this)

    def _resolve_subquery(self, node: exp.Subquery) -> None:
        is_lateral = isinstance(node.parent, exp.Lateral)
        if is_lateral:
            self._resolving_laterals.add(id(node))
        try:
            self._resolve_query_node(node.this)
        finally:
            if is_lateral:
                self._resolving_laterals.discard(id(node))
        inner_f, inner_nn, inner_all, inner_pos = self._get_query_meta(node.this)
        out_set = set(inner_f)
        out_nn = set(inner_nn)
        out_all = set(inner_all)
        out_pos = list(inner_pos) if inner_pos is not None else None
        alias_node = node.args.get("alias") or (node.parent.args.get("alias") if is_lateral else None)
        if isinstance(alias_node, exp.TableAlias) and alias_node.columns:
            if inner_pos is not None and len(alias_node.columns) == len(inner_pos):
                out_pos = [
                    (col_id.name.lower() if col_id.name else None, kind, sub_f, sub_nn, sub_a)
                    for col_id, (_, kind, sub_f, sub_nn, sub_a) in zip(alias_node.columns, inner_pos)
                ]
                out_set, out_nn, out_all = _pos_to_col_sets(out_pos)
            elif isinstance(node.this, exp.Values):
                out_all = {col_id.name.lower() for col_id in alias_node.columns if col_id.name}
        self.subquery_float_cols[id(node)] = out_set
        self.subquery_non_num_cols[id(node)] = out_nn
        self.subquery_all_cols[id(node)] = out_all
        self.subquery_pos_cols[id(node)] = out_pos
        parent_rel = node.parent if is_lateral else node
        in_anti_semi = isinstance(parent_rel.parent, exp.Join) and (parent_rel.parent.kind or "").upper() in ("ANTI", "SEMI")
        eff_alias = alias_node.name if isinstance(alias_node, exp.TableAlias) and alias_node.name else node.alias
        if eff_alias and not in_anti_semi:
            sc = node.find_ancestor(*_SCOPE_TYPES)
            sc_id = id(sc) if sc else "root"
            self.subq_by_scope.setdefault(sc_id, {})[eff_alias.lower()] = out_set
            self.subq_nn_by_scope.setdefault(sc_id, {})[eff_alias.lower()] = out_nn
            self.subq_all_by_scope.setdefault(sc_id, {})[eff_alias.lower()] = out_all

    def _resolve_set_operation(self, node: exp.SetOperation, with_exp: t.Any) -> None:
        self._resolve_query_node(node.left)
        self._resolve_query_node(node.right)
        for child_q in _iter_direct_child_queries(node, skip_with=with_exp):
            self._resolve_query_node(child_q)
        lf, lnn, lall, lpos = self._get_query_meta(node.left)
        rf, rnn, rall, rpos = self._get_query_meta(node.right)
        is_by_name = bool(node.args.get("by_name"))
        if is_by_name and lpos is not None and rpos is not None and all(e[0] for e in lpos) and all(e[0] for e in rpos):
            l_by_name = {e[0]: e for e in lpos}
            r_by_name = {e[0]: e for e in rpos}
            ordered_names = list(l_by_name.keys()) + [k for k in r_by_name if k not in l_by_name]
            merged_pos = []
            for col_name in ordered_names:
                l_entry = l_by_name.get(col_name)
                r_entry = r_by_name.get(col_name)
                if l_entry is not None and r_entry is not None:
                    merged_nn_sub = l_entry[3] | r_entry[3]
                    merged_f_sub = (l_entry[2] | r_entry[2]) - merged_nn_sub
                    merged_pos.append((
                        col_name,
                        _merge_kinds(l_entry[1], r_entry[1]),
                        merged_f_sub,
                        merged_nn_sub,
                        l_entry[4] | r_entry[4],
                    ))
                else:
                    merged_pos.append(l_entry if l_entry is not None else r_entry)
            self.query_pos_cols[id(node)] = merged_pos
            out_f, out_nn, out_a = _pos_to_col_sets(merged_pos)
            self.query_float_cols[id(node)] = out_f
            self.query_non_num_cols[id(node)] = out_nn
            self.query_all_cols[id(node)] = out_a
        elif not is_by_name and lpos is not None and rpos is not None and len(lpos) == len(rpos):
            merged_pos = []
            for l_entry, r_entry in zip(lpos, rpos):
                merged_nn_sub = l_entry[3] | r_entry[3]
                merged_f_sub = (l_entry[2] | r_entry[2]) - merged_nn_sub
                merged_pos.append((
                    l_entry[0],
                    _merge_kinds(l_entry[1], r_entry[1]),
                    merged_f_sub,
                    merged_nn_sub,
                    l_entry[4] | r_entry[4],
                ))
            self.query_pos_cols[id(node)] = merged_pos
            out_f, out_nn, out_a = _pos_to_col_sets(merged_pos)
            self.query_float_cols[id(node)] = out_f
            self.query_non_num_cols[id(node)] = out_nn
            self.query_all_cols[id(node)] = out_a
        else:
            merged_nn = lnn | rnn
            self.query_non_num_cols[id(node)] = merged_nn
            self.query_float_cols[id(node)] = (lf | rf) - merged_nn
            self.query_all_cols[id(node)] = lall | rall
            self.query_pos_cols[id(node)] = None

    def _resolve_select(self, node: exp.Select, with_exp: t.Any) -> None:
        self._resolving_select_sources.add(id(node))
        try:
            for src_key in ("from_", "from", "joins", "laterals", "pivots"):
                val = node.args.get(src_key)
                if not val:
                    continue
                items = val if isinstance(val, list) else [val]
                for item in items:
                    if isinstance(item, exp.Expression):
                        if isinstance(item, (exp.Subquery, exp.Select, exp.SetOperation, exp.Values)):
                            self._resolve_query_node(item)
                        else:
                            for child_q in _iter_direct_child_queries(item, skip_with=with_exp):
                                self._resolve_query_node(child_q)
        finally:
            self._resolving_select_sources.discard(id(node))

        for arg_k, val in node.args.items():
            if not val or arg_k in ("with_", "from_", "from", "joins", "laterals", "pivots"):
                continue
            items = val if isinstance(val, list) else [val]
            for item in items:
                if isinstance(item, exp.Expression):
                    if isinstance(item, (exp.Subquery, exp.Select, exp.SetOperation, exp.Values)):
                        self._resolve_query_node(item)
                    else:
                        for child_q in _iter_direct_child_queries(item, skip_with=with_exp):
                            self._resolve_query_node(child_q)

        out_set: t.Set[str] = set()
        out_nn: t.Set[str] = set()
        out_all: t.Set[str] = set()
        pos_list: t.Optional[t.List[OrderedColInfo]] = []
        alias_set: t.Set[str] = set()
        alias_nn_set: t.Set[str] = set()
        alias_all_set: t.Set[str] = set()
        self.select_alias_floats[id(node)] = alias_set
        self.select_alias_non_num[id(node)] = alias_nn_set
        self.select_alias_all[id(node)] = alias_all_set
        for proj in node.expressions:
            if isinstance(proj, exp.Star) or (isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)):
                rel_l = proj.table.lower() if isinstance(proj, exp.Column) and proj.table else None
                star_node = proj if isinstance(proj, exp.Star) else proj.this
                direct = self._direct_relation_sources(node, rel_l, ref_node=proj)
                star_f: t.Set[str] = set()
                star_nn: t.Set[str] = set()
                star_all: t.Set[str] = set()
                star_pos: t.Optional[t.List[OrderedColInfo]] = [] if direct else None
                for _, _, fset, nnset, aset, src_pos in direct:
                    star_f.update(fset)
                    star_nn.update(nnset)
                    star_all.update(aset)
                    if star_pos is not None:
                        if src_pos is not None:
                            star_pos.extend(src_pos)
                        else:
                            star_pos = None

                except_cols = star_node.args.get("except_") or ()
                if except_cols:
                    excl = {e.name.lower() for e in except_cols if getattr(e, "name", None)}
                    star_f = {p for p in star_f if p not in excl and p.split(".", 1)[0] not in excl}
                    star_nn = {p for p in star_nn if p not in excl and p.split(".", 1)[0] not in excl}
                    star_all = {p for p in star_all if p not in excl and p.split(".", 1)[0] not in excl}
                    if star_pos is not None:
                        star_pos = [entry for entry in star_pos if entry[0] not in excl]

                replace_cols = star_node.args.get("replace") or ()
                for rep in replace_cols:
                    if not isinstance(rep, exp.Alias) or not rep.alias:
                        continue
                    rname = rep.alias.lower()
                    rkind = self._expr_type_kind(rep.this, node)
                    rf, rnn, ra = self._expr_struct_subpaths(rep.this, node)
                    prefix = f"{rname}."
                    star_f = {p for p in star_f if p != rname and not p.startswith(prefix)}
                    star_nn = {p for p in star_nn if p != rname and not p.startswith(prefix)}
                    star_all = {p for p in star_all if p != rname and not p.startswith(prefix)}
                    star_all.add(rname)
                    if rkind == "float":
                        star_f.add(rname)
                    elif rkind == "other":
                        star_nn.add(rname)
                    for sp in rf:
                        star_f.add(f"{prefix}{sp}")
                    for sp in rnn:
                        star_nn.add(f"{prefix}{sp}")
                    for sp in ra:
                        star_all.add(f"{prefix}{sp}")
                    if star_pos is not None:
                        star_pos = [
                            (rname, rkind, rf, rnn, ra) if entry[0] == rname else entry
                            for entry in star_pos
                        ]

                rename_cols = star_node.args.get("rename") or ()
                rename_map: t.Dict[str, str] = {}
                for ren in rename_cols:
                    if not isinstance(ren, exp.Alias) or not getattr(ren.this, "name", None) or not ren.alias:
                        continue
                    old_n = ren.this.name.lower()
                    new_n = ren.alias.lower()
                    if old_n != new_n:
                        rename_map[old_n] = new_n
                if rename_map:
                    def _remap_renamed_path(p: str) -> str:
                        if "." in p:
                            head, rest = p.split(".", 1)
                            mapped = rename_map.get(head)
                            return f"{mapped}.{rest}" if mapped is not None else p
                        return rename_map.get(p, p)

                    star_f = {_remap_renamed_path(p) for p in star_f}
                    star_nn = {_remap_renamed_path(p) for p in star_nn}
                    star_all = {_remap_renamed_path(p) for p in star_all}
                    if star_pos is not None:
                        star_pos = [
                            (rename_map.get(entry[0], entry[0]), entry[1], entry[2], entry[3], entry[4])
                            if entry[0] is not None
                            else entry
                            for entry in star_pos
                        ]

                out_set.update(star_f)
                out_nn.update(star_nn)
                out_all.update(star_all)
                if pos_list is not None:
                    if star_pos is not None:
                        pos_list.extend(star_pos)
                    else:
                        pos_list = None
            elif isinstance(proj, exp.Alias):
                kind = self._expr_type_kind(proj.this, node)
                sub_f, sub_nn, sub_a = self._expr_struct_subpaths(proj.this, node)
                aname = proj.alias.lower() if proj.alias else None
                if aname:
                    out_all.add(aname)
                    alias_all_set.add(aname)
                    if kind == "float":
                        out_set.add(aname)
                        alias_set.add(aname)
                    elif kind == "other":
                        out_nn.add(aname)
                        alias_nn_set.add(aname)
                    for sp in sub_f:
                        path = f"{aname}.{sp}"
                        out_set.add(path)
                        alias_set.add(path)
                    for sp in sub_nn:
                        path = f"{aname}.{sp}"
                        out_nn.add(path)
                        alias_nn_set.add(path)
                    for sp in sub_a:
                        path = f"{aname}.{sp}"
                        out_all.add(path)
                        alias_all_set.add(path)
                if pos_list is not None:
                    pos_list.append((aname, kind, sub_f, sub_nn, sub_a))
            elif isinstance(proj, (exp.Column, exp.Dot)):
                kind = self._expr_type_kind(proj, node)
                sub_f, sub_nn, sub_a = self._expr_struct_subpaths(proj, node)
                parts = _extract_col_parts(proj)
                cname = parts[-1].lower() if parts else None
                if cname:
                    out_all.add(cname)
                    if kind == "float":
                        out_set.add(cname)
                    elif kind == "other":
                        out_nn.add(cname)
                    for sp in sub_f:
                        out_set.add(f"{cname}.{sp}")
                    for sp in sub_nn:
                        out_nn.add(f"{cname}.{sp}")
                    for sp in sub_a:
                        out_all.add(f"{cname}.{sp}")
                if pos_list is not None:
                    pos_list.append((cname, kind, sub_f, sub_nn, sub_a))
            else:
                if pos_list is not None:
                    sub_f, sub_nn, sub_a = self._expr_struct_subpaths(proj, node)
                    pos_list.append((None, self._expr_type_kind(proj, node), sub_f, sub_nn, sub_a))
        self.query_float_cols[id(node)] = out_set
        self.query_non_num_cols[id(node)] = out_nn
        self.query_all_cols[id(node)] = out_all
        self.query_pos_cols[id(node)] = pos_list
        self.select_alias_floats[id(node)] = alias_set
        self.select_alias_non_num[id(node)] = alias_nn_set
        self.select_alias_all[id(node)] = alias_all_set

    def _resolve_query_node(self, node: t.Optional[exp.Expression]) -> None:
        if node is None or id(node) in self.resolved_nodes:
            return
        self.resolved_nodes.add(id(node))

        is_select = isinstance(node, exp.Select)
        if is_select:
            self._resolving_select_sources.add(id(node))
        try:
            with_exp = node.args.get("with_") if isinstance(node, (exp.Select, exp.SetOperation, exp.Update, exp.Delete)) else None
            if isinstance(with_exp, exp.With):
                for cte in with_exp.expressions:
                    self._resolve_query_node(cte)

            if isinstance(node, exp.Values):
                self._resolve_values(node)
            elif isinstance(node, exp.CTE):
                self._resolve_cte(node)
            elif isinstance(node, exp.Subquery):
                self._resolve_subquery(node)
            elif isinstance(node, exp.SetOperation):
                self._resolve_set_operation(node, with_exp)
            elif is_select:
                self._resolve_select(node, with_exp)
            else:
                for child_q in node.find_all(exp.Select, exp.SetOperation, exp.Subquery, exp.CTE, exp.Values):
                    self._resolve_query_node(child_q)
        finally:
            if is_select:
                self._resolving_select_sources.discard(id(node))
