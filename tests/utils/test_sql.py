import os
import sys
import unittest



try:
    import sqlglot
    from sqlglot import exp, parse_one
    from utils.sql import (
        parse_into_select_exp,
        extract_main_table,
        dialect_insensitive_tbl_name,
        identifier_requires_quoting,
        split_and_conditions,
        ExtractedTablePushdown,
        TablePushdownExtractor,
    )
    SQLGLOT_AVAILABLE = True
except ImportError:
    SQLGLOT_AVAILABLE = False


@unittest.skipUnless(SQLGLOT_AVAILABLE, "sqlglot is not available")
class TestSqlUtils(unittest.TestCase):
    # ==========================
    # parse_into_select_exp
    # ==========================
    def test_parse_into_select_exp_select_query(self):
        query = "SELECT id, name FROM users WHERE id > 10"
        res = parse_into_select_exp(query)
        self.assertIsInstance(res, exp.Select)
        self.assertEqual(res.sql(), query)

    def test_parse_into_select_exp_ast_objects(self):
        select_node = exp.select("a").from_("tbl")
        self.assertIs(parse_into_select_exp(select_node), select_node)

        table_node = exp.table_("orders")
        res = parse_into_select_exp(table_node)
        self.assertIsInstance(res, exp.Select)
        self.assertEqual(res.sql(), "SELECT * FROM orders")

    def test_parse_into_select_exp_type_errors(self):
        # A standalone column identifier expression or non-table string
        var_node = exp.var("x")
        with self.assertRaises(TypeError):
            parse_into_select_exp(var_node)

        with self.assertRaises(TypeError):
            parse_into_select_exp(123)

        # Standalone identifier string is parsed as Column, which raises TypeError
        with self.assertRaises(TypeError):
            parse_into_select_exp("my_table")

    def test_parse_into_select_exp_parse_error(self):
        with self.assertRaises(ValueError):
            parse_into_select_exp("SELECT FROM WHERE ;;;")

    # ==========================
    # extract_main_table
    # ==========================
    def test_extract_main_table_simple(self):
        self.assertEqual(extract_main_table("SELECT * FROM users"), "users")
        self.assertEqual(extract_main_table("SELECT * FROM schema1.users"), "schema1.users")

    def test_extract_main_table_cte(self):
        query = "WITH my_cte AS (SELECT * FROM raw_data) SELECT * FROM my_cte"
        self.assertEqual(extract_main_table(query), "raw_data")

    def test_extract_main_table_join(self):
        query = "SELECT * FROM orders o JOIN customers c ON o.customer_id = c.id"
        self.assertEqual(extract_main_table(query), "orders")

    def test_extract_main_table_union(self):
        query = "SELECT * FROM table_a UNION ALL SELECT * FROM table_b"
        self.assertEqual(extract_main_table(query), "table_a")

    def test_extract_main_table_dml_ddl(self):
        self.assertEqual(extract_main_table("CREATE TABLE new_tbl AS SELECT * FROM old_tbl"), "new_tbl")
        self.assertEqual(extract_main_table("INSERT INTO target_tbl SELECT * FROM src"), "target_tbl")
        self.assertEqual(extract_main_table("TRUNCATE TABLE my_tbl"), "my_tbl")

    def test_extract_main_table_quoting_and_dialect(self):
        query = "SELECT * FROM users"
        res_quoted = extract_main_table(query, quoted=True, dialect="postgres")
        self.assertEqual(res_quoted, '"users"')

        res_unquoted = extract_main_table(query, quoted=False, dialect="postgres")
        self.assertEqual(res_unquoted, "users")

    def test_extract_main_table_no_physical_table(self):
        # Table-generating functions in the FROM clause
        query = "SELECT * FROM generate_series(1, 10)"
        with self.assertRaises(ValueError):
            extract_main_table(query)

    # ==========================
    # dialect_insensitive_tbl_name
    # ==========================
    def test_dialect_insensitive_tbl_name(self):
        self.assertEqual(dialect_insensitive_tbl_name("", "postgres"), "")
        self.assertIsNone(dialect_insensitive_tbl_name(None, "postgres"))

        # From MySQL backticks to standard SQL quotes
        res = dialect_insensitive_tbl_name("`mydb`.`mytable`", from_dialect="mysql")
        self.assertEqual(res, '"mydb"."mytable"')

        # Expression
        tbl_exp = exp.table_("my_table", db="my_db")
        self.assertEqual(dialect_insensitive_tbl_name(tbl_exp, "postgres"), "my_db.my_table")

    # ==========================
    # identifier_requires_quoting
    # ==========================
    def test_identifier_requires_quoting(self):
        # With identify_setting=False
        self.assertFalse(identifier_requires_quoting("valid_column", "postgres", identify_setting=False))

        # With identify_setting=True
        self.assertTrue(identifier_requires_quoting("valid_column", "postgres", identify_setting=True))

        # Reserved keywords
        self.assertTrue(identifier_requires_quoting("select", "postgres"))
        self.assertTrue(identifier_requires_quoting("order", "postgres"))

        # Identifier with special characters when forced
        self.assertTrue(identifier_requires_quoting("col-name", "postgres", identify_setting=True))

    # ==========================
    # split_and_conditions
    # ==========================
    def test_split_and_conditions(self):
        self.assertEqual(split_and_conditions(None), [])

        cond = parse_one("a = 1 AND b = 2 AND (c = 3 AND d = 4)")
        parts = split_and_conditions(cond)
        sql_parts = {p.sql() for p in parts}
        self.assertEqual(sql_parts, {"a = 1", "b = 2", "c = 3", "d = 4"})

    # ==========================
    # TablePushdownExtractor
    # ==========================
    def test_table_pushdown_extractor_single_table_where(self):
        ast = parse_one("SELECT * FROM users u WHERE u.age > 21 AND u.status = 'ACTIVE'")
        extractor = TablePushdownExtractor(ast)
        results = extractor.extract()

        self.assertEqual(len(results), 1)
        data = results[0]
        self.assertEqual(data.table_name, "users")
        self.assertEqual(data.alias, "u")
        # Column qualifier 'u.' must be stripped in condition_sql
        self.assertEqual(data.condition_sql, "age > 21 AND status = 'ACTIVE'")

    def test_table_pushdown_extractor_multi_table_join_where(self):
        ast = parse_one(
            "SELECT * FROM users u "
            "JOIN orders o ON u.id = o.user_id "
            "WHERE u.age > 21 AND o.amount > 100 AND u.id = o.user_id"
        )
        extractor = TablePushdownExtractor(ast)
        results = extractor.extract()

        table_data = {r.alias: r for r in results}
        self.assertEqual(table_data["u"].condition_sql, "age > 21")
        self.assertEqual(table_data["o"].condition_sql, "amount > 100")

    def test_table_pushdown_extractor_left_join_safety(self):
        ast = parse_one(
            "SELECT * FROM users u "
            "LEFT JOIN orders o ON u.id = o.user_id AND o.status = 'COMPLETED'"
        )
        extractor = TablePushdownExtractor(ast)
        results = extractor.extract()

        table_data = {r.alias: r for r in results}
        # In LEFT JOIN, ON condition for right table ('orders') is pushable
        self.assertEqual(table_data["o"].condition_sql, "status = 'COMPLETED'")
        # But users must not have condition pushed from the ON clause
        self.assertIsNone(table_data["u"].condition_sql)

    def test_table_pushdown_extractor_repeated_calls(self):
        ast = parse_one("SELECT * FROM users WHERE active = true")
        extractor = TablePushdownExtractor(ast)
        first_run = extractor.extract()
        self.assertEqual(first_run[0].condition_sql, "active = TRUE")

        # Second call must clear previous conditions and produce same result without duplicating
        second_run = extractor.extract()
        self.assertEqual(second_run[0].condition_sql, "active = TRUE")

    def test_table_pushdown_extractor_case_insensitive_qualifiers(self):
        ast = parse_one("SELECT T1.id FROM db.t1 WHERE T1.status = 'OK'")
        extractor = TablePushdownExtractor(ast)
        results = extractor.extract()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].condition_sql, "status = 'OK'")
        col = next(c for c in ast.find_all(exp.Column) if c.name == "id")
        self.assertIs(extractor.get_table_for_column(col), results[0].table_node)

    def test_table_pushdown_extractor_subquery_and_cte_scopes(self):
        # Unqualified column in WHERE of physical table joined with subquery must NOT push down
        ast = parse_one(
            "SELECT t1.id FROM db.t1 t1 "
            "JOIN (SELECT id, 999 AS amt FROM db.t2) sub ON t1.id = sub.id "
            "WHERE amt = 999"
        )
        extractor = TablePushdownExtractor(ast)
        results = {r.table_name: r for r in extractor.extract()}
        self.assertIsNone(results["t1"].condition_sql)
        self.assertIsNone(results["t2"].condition_sql)

        # Unqualified column in WHERE of physical table joined with CTE must NOT push down
        ast_cte = parse_one(
            "WITH c AS (SELECT id, val FROM db.t2) "
            "SELECT t1.id FROM db.t1 t1 JOIN c ON t1.id = c.id WHERE val = 'x'"
        )
        extractor_cte = TablePushdownExtractor(ast_cte)
        results_cte = {r.table_name: r for r in extractor_cte.extract()}
        self.assertIsNone(results_cte["t1"].condition_sql)

        # Subquery selecting from sub2 must not bind outer unqualified column to inner table
        ast_nested = parse_one("SELECT * FROM (SELECT x FROM db.t2) sub WHERE x = 1")
        extractor_nested = TablePushdownExtractor(ast_nested)
        results_nested = {r.table_name: r for r in extractor_nested.extract()}
        self.assertIsNone(results_nested["t2"].condition_sql)

    def test_table_pushdown_extractor_table_function_and_qualified_cte_shadow(self):
        # Nameless table-generating function joined with physical table must block unqualified pushdown
        ast_func = parse_one(
            "SELECT t1.id FROM db.t1 t1 "
            "JOIN generate_series(1, 5) gs ON t1.id = gs.generate_series "
            "WHERE val = 1"
        )
        extractor_func = TablePushdownExtractor(ast_func)
        results_func = {r.table_name: r for r in extractor_func.extract()}
        self.assertIsNone(results_func["t1"].condition_sql)

        # Qualified physical table with same leaf name as a CTE must still be extracted
        ast_shadow = parse_one(
            "WITH orders AS (SELECT * FROM prod.orders WHERE prod.orders.status = 'OPEN') "
            "SELECT * FROM orders"
        )
        extractor_shadow = TablePushdownExtractor(ast_shadow)
        results_shadow = extractor_shadow.extract()
        self.assertEqual(len(results_shadow), 1)
        self.assertEqual(results_shadow[0].table_name, "orders")
        self.assertEqual(results_shadow[0].condition_sql, "status = 'OPEN'")

    def test_table_pushdown_extractor_outer_join_where_safety(self):
        # LEFT JOIN: right-side WHERE predicate must NOT be pushed to nullable 'o'
        ast_left = parse_one(
            "SELECT * FROM users u "
            "LEFT JOIN orders o ON u.id = o.user_id "
            "WHERE o.id IS NULL AND u.age > 21"
        )
        res_left = {r.alias: r for r in TablePushdownExtractor(ast_left).extract()}
        self.assertEqual(res_left["u"].condition_sql, "age > 21")
        self.assertIsNone(res_left["o"].condition_sql)

        # RIGHT JOIN: left-side WHERE predicate must NOT be pushed to nullable 'u'
        ast_right = parse_one(
            "SELECT * FROM users u "
            "RIGHT JOIN orders o ON u.id = o.user_id "
            "WHERE u.id IS NULL AND o.amount > 10"
        )
        res_right = {r.alias: r for r in TablePushdownExtractor(ast_right).extract()}
        self.assertIsNone(res_right["u"].condition_sql)
        self.assertEqual(res_right["o"].condition_sql, "amount > 10")

        # FULL OUTER JOIN: neither side may receive WHERE pushdowns
        ast_full = parse_one(
            "SELECT * FROM users u "
            "FULL OUTER JOIN orders o ON u.id = o.user_id "
            "WHERE u.id IS NULL OR u.age > 10"
        )
        res_full = {r.alias: r for r in TablePushdownExtractor(ast_full).extract()}
        self.assertIsNone(res_full["u"].condition_sql)
        self.assertIsNone(res_full["o"].condition_sql)

    def test_table_pushdown_extractor_struct_pushdown_and_qualifier_disambiguation(self):
        # 3-part struct ref st_join.meta.k must NOT resolve to joined table db.meta
        ast_join = parse_one("SELECT st_join.meta.k FROM db.st_join JOIN db.meta ON st_join.id = meta.id")
        ext_join = TablePushdownExtractor(ast_join)
        col_k = next(c for c in ast_join.find_all(exp.Column) if c.name == "k")
        self.assertIsNone(ext_join.get_table_for_column(col_k))

        # Single-table nested struct predicates extract cleanly with table qualifiers stripped
        for sql, expected in [
            ("SELECT id FROM db.st WHERE meta.k = 'alpha'", "meta.k = 'alpha'"),
            ("SELECT id FROM db.st t WHERE t.meta.k = 'alpha'", "meta.k = 'alpha'"),
            ("SELECT id FROM db.st WHERE db.st.meta.k = 'alpha'", "meta.k = 'alpha'"),
            ("SELECT id FROM db.st t WHERE t.meta.sub.v > 15", "meta.sub.v > 15"),
        ]:
            with self.subTest(sql=sql):
                res = TablePushdownExtractor(parse_one(sql)).extract()
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0].condition_sql, expected)

    def test_table_pushdown_extractor_anti_join_and_left_join_subquery_on_safety(self):
        # ANTI JOIN: left-side ON predicate determines match eligibility; pushing it to left drops unmatched rows
        ast_anti = parse_one(
            "SELECT a.id, a.y FROM db.a ANTI JOIN db.b ON a.id = b.id AND a.y = 1 AND b.z = 2"
        )
        res_anti = {r.table_name: r for r in TablePushdownExtractor(ast_anti).extract()}
        self.assertIsNone(res_anti["a"].condition_sql)
        self.assertEqual(res_anti["b"].condition_sql, "z = 2")

        # LEFT JOIN with non-table RHS (subquery): left-side ON predicate must NOT push to left table
        ast_left_sub = parse_one(
            "SELECT a.id, a.y FROM db.a LEFT JOIN (SELECT 1 AS id) sub ON a.id = sub.id AND a.y = 1"
        )
        res_left_sub = {r.table_name: r for r in TablePushdownExtractor(ast_left_sub).extract()}
        self.assertIsNone(res_left_sub["a"].condition_sql)


if __name__ == "__main__":
    unittest.main()
