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

    def test_parse_into_select_exp_unknown_dialect_falls_back(self):
        res = parse_into_select_exp("SELECT 1", dialect="nonexistent_dialect")
        self.assertIsInstance(res, exp.Select)

    def test_parse_into_select_exp_token_error_raises_value_error(self):
        with self.assertRaises(ValueError):
            parse_into_select_exp("SELECT 'unclosed FROM users")

    def test_extract_main_table_select_without_from_raises_value_error_not_key_error(self):
        with self.assertRaises(ValueError):
            extract_main_table("SELECT 1")

    def test_extract_main_table_cte_case_insensitive_and_qualified_shadow(self):
        self.assertEqual(
            extract_main_table("WITH my_cte AS (SELECT * FROM raw_data) SELECT * FROM MY_CTE"),
            "raw_data",
        )
        self.assertEqual(
            extract_main_table("WITH orders AS (SELECT * FROM prod.orders) SELECT * FROM orders"),
            "prod.orders",
        )

    def test_identifier_requires_quoting_always_and_special_chars(self):
        self.assertTrue(identifier_requires_quoting("col-name", "postgres", identify_setting="always"))
        self.assertTrue(identifier_requires_quoting("my col", "postgres"))
        self.assertTrue(identifier_requires_quoting("col-name", "postgres"))

    def test_table_pushdown_extractor_does_not_push_correlated_subquery_to_outer_table(self):
        ast_exists = parse_one(
            "SELECT * FROM users u WHERE NOT EXISTS "
            "(SELECT 1 FROM orders o WHERE o.user_id = u.id AND u.tier = 'BLOCKED')"
        )
        res_exists = {r.alias: r for r in TablePushdownExtractor(ast_exists).extract()}
        self.assertIsNone(res_exists["u"].condition_sql)

        ast_scalar = parse_one(
            "SELECT u.id, (SELECT COUNT(*) FROM orders o WHERE o.user_id = u.id AND u.active = TRUE) "
            "FROM users u"
        )
        res_scalar = {r.alias: r for r in TablePushdownExtractor(ast_scalar).extract()}
        self.assertIsNone(res_scalar["u"].condition_sql)

    def test_table_pushdown_extractor_right_anti_join_does_not_push_to_preserved_right_table(self):
        ast = parse_one("SELECT * FROM db.a RIGHT ANTI JOIN db.b ON a.id = b.id AND b.z = 2")
        res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
        self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_inner_join_on_does_not_push_to_prior_left_join_nullable_table(self):
        ast = parse_one(
            "SELECT * FROM a LEFT JOIN b ON a.id = b.id INNER JOIN c ON a.id = c.id AND b.status IS NULL"
        )
        res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
        self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_delete_using_subquery_and_cte(self):
        ast_sub = parse_one(
            "DELETE FROM target USING (SELECT id, x FROM src) sub WHERE target.id = sub.id AND x = 1",
            dialect="postgres",
        )
        res_sub = {r.table_name: r for r in TablePushdownExtractor(ast_sub).extract()}
        self.assertIsNone(res_sub["target"].condition_sql)

        ast_cte = parse_one(
            "WITH c AS (SELECT id, x FROM src) DELETE FROM target USING c WHERE target.id = c.id AND x = 1",
            dialect="postgres",
        )
        res_cte = {r.table_name: r for r in TablePushdownExtractor(ast_cte).extract()}
        self.assertIsNone(res_cte["target"].condition_sql)

    def test_table_pushdown_extractor_parenthesized_left_join_nullable_safety(self):
        ast = parse_one("SELECT * FROM a LEFT JOIN (b JOIN c ON b.id = c.id) ON a.id = b.id WHERE b.x IS NULL")
        res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
        self.assertIsNone(res["b"].condition_sql)

    def test_extract_main_table_without_physical_table_raises_value_error(self):
        for query in (
            "SELECT 1 AS fake_table",
            "SELECT * FROM (SELECT 1) sub",
            "SELECT my_col",
            "WITH c AS (SELECT 1) SELECT * FROM c",
        ):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    extract_main_table(query)

    def test_dialect_insensitive_tbl_name_handles_token_error(self):
        self.assertEqual(dialect_insensitive_tbl_name("'unclosed", "postgres"), "'unclosed")

    def test_table_pushdown_extractor_parenthesized_from_outer_joins_safety(self):
        with self.subTest("left_join_in_from"):
            ast = parse_one("SELECT * FROM (a LEFT JOIN b ON a.id = b.id) WHERE b.id IS NULL")
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["b"].condition_sql)

        with self.subTest("right_join_in_from"):
            ast = parse_one("SELECT * FROM (a RIGHT JOIN b ON a.id = b.id) WHERE a.id IS NULL")
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["a"].condition_sql)

        with self.subTest("full_outer_join_in_from"):
            ast = parse_one(
                "SELECT * FROM (a FULL OUTER JOIN b ON a.id = b.id) WHERE a.x IS NULL AND b.y IS NULL"
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["a"].condition_sql)
            self.assertIsNone(res["b"].condition_sql)

        with self.subTest("left_join_in_from_followed_by_inner_join_on"):
            ast = parse_one(
                "SELECT * FROM (a LEFT JOIN b ON a.id = b.id) "
                "INNER JOIN c ON a.id = c.id AND b.status IS NULL"
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_update_from_left_join_nullable_safety(self):
        ast = parse_one(
            "UPDATE target SET v = 1 FROM a LEFT JOIN b ON a.id = b.id "
            "WHERE target.id = a.id AND b.x IS NULL",
            dialect="postgres",
        )
        res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
        self.assertIsNone(res["b"].condition_sql)

    def test_extract_main_table_dml_target_not_resolved_as_cte(self):
        cases = [
            (
                "WITH target_tbl AS (SELECT * FROM real_src) INSERT INTO target_tbl SELECT * FROM target_tbl",
                "target_tbl",
            ),
            ("WITH t AS (SELECT * FROM real_src) UPDATE t SET x = 1", "t"),
            ("WITH t AS (SELECT * FROM real_src) DELETE FROM t WHERE x = 1", "t"),
        ]
        for query, expected in cases:
            with self.subTest(query=query):
                self.assertEqual(extract_main_table(query), expected)

    def test_extract_main_table_finds_physical_table_in_join_and_later_union_branch(self):
        cases = [
            ("SELECT * FROM (SELECT 1 AS id) a JOIN users u ON a.id = u.id", "users"),
            (
                "WITH u AS (SELECT 1 AS id UNION ALL SELECT id FROM users) SELECT * FROM u",
                "users",
            ),
        ]
        for query, expected in cases:
            with self.subTest(query=query):
                self.assertEqual(extract_main_table(query), expected)

    def test_table_pushdown_extractor_does_not_emit_dml_alias_target_as_physical_table(self):
        with self.subTest("mysql_delete"):
            ast = parse_one(
                "DELETE u FROM users u LEFT JOIN orders o ON u.id = o.user_id WHERE o.id IS NULL",
                read="mysql",
            )
            self.assertEqual(
                [r.table_name for r in TablePushdownExtractor(ast).extract()],
                ["users", "orders"],
            )

        with self.subTest("tsql_update"):
            ast = parse_one(
                "UPDATE u SET u.v = 1 FROM users u LEFT JOIN orders o ON u.id = o.uid WHERE o.id IS NULL",
                read="tsql",
            )
            self.assertEqual(
                [r.table_name for r in TablePushdownExtractor(ast).extract()],
                ["users", "orders"],
            )

    def test_table_pushdown_extractor_does_not_push_down_select_list_alias(self):
        ast = parse_one("SELECT id, a + b AS total FROM orders WHERE total > 100")
        res = TablePushdownExtractor(ast).extract()
        self.assertEqual(len(res), 1)
        self.assertIsNone(res[0].condition_sql)

    def test_extract_main_table_falls_back_past_table_function_in_join_and_union(self):
        with self.subTest("join"):
            self.assertEqual(
                extract_main_table("SELECT * FROM generate_series(1, 10) JOIN users ON TRUE"),
                "users",
            )
        with self.subTest("union"):
            self.assertEqual(
                extract_main_table("SELECT * FROM generate_series(1, 10) UNION ALL SELECT * FROM users"),
                "users",
            )

    def test_extract_main_table_resolves_join_table_inside_cte(self):
        self.assertEqual(
            extract_main_table(
                "WITH c1 AS (SELECT * FROM (SELECT 1) sub JOIN base_tbl ON TRUE) SELECT * FROM c1"
            ),
            "base_tbl",
        )

    def test_extract_main_table_resolves_dml_alias_target_to_physical_table(self):
        with self.subTest("tsql_update_alias"):
            self.assertEqual(
                extract_main_table("UPDATE u SET u.v = 1 FROM users u", dialect="tsql"),
                "users",
            )
        with self.subTest("mysql_delete_using_alias"):
            self.assertEqual(
                extract_main_table(
                    "DELETE FROM u USING users u JOIN orders o ON u.id = o.user_id",
                    dialect="mysql",
                ),
                "users",
            )

    def test_table_pushdown_extractor_mysql_delete_using_alias_not_emitted_as_physical_table(self):
        ast = parse_one(
            "DELETE FROM u USING users u LEFT JOIN orders o ON u.id = o.user_id WHERE o.id IS NULL",
            read="mysql",
        )
        self.assertEqual(
            [r.table_name for r in TablePushdownExtractor(ast).extract()],
            ["users", "orders"],
        )

    def test_table_pushdown_extractor_does_not_push_unqualified_correlated_subquery_column_to_inner_table(self):
        with self.subTest("exists_subquery"):
            ast = parse_one(
                "SELECT u.id FROM users u "
                "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.uid = u.id AND tier = 'VIP')"
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["o"].condition_sql)

        with self.subTest("scalar_subquery"):
            ast = parse_one(
                "SELECT u.id, (SELECT MAX(o.amt) FROM orders o WHERE o.uid = u.id AND outer_only_col = 1) "
                "FROM users u"
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["o"].condition_sql)

    def test_extract_main_table_resolves_multi_table_delete_joined_target(self):
        with self.subTest("mysql"):
            self.assertEqual(
                extract_main_table(
                    "DELETE o FROM users u JOIN orders o ON u.id = o.uid",
                    dialect="mysql",
                ),
                "orders",
            )
        with self.subTest("tsql"):
            self.assertEqual(
                extract_main_table(
                    "DELETE o FROM users u JOIN orders o ON u.id = o.uid",
                    dialect="tsql",
                ),
                "orders",
            )

    def test_table_pushdown_extractor_does_not_push_where_into_pivot_or_unpivot(self):
        with self.subTest("pivot"):
            ast = parse_one(
                'SELECT * FROM sales PIVOT (SUM(amount) FOR yr IN (2024, 2025)) WHERE "2024" > 100',
                dialect="duckdb",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)
        with self.subTest("unpivot"):
            ast = parse_one(
                "SELECT * FROM sales UNPIVOT (val FOR quarter IN (q1, q2)) WHERE val > 100",
                dialect="duckdb",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

    def test_table_pushdown_extractor_does_not_push_where_before_tablesample(self):
        ast = parse_one(
            "SELECT * FROM users TABLESAMPLE BERNOULLI (10) WHERE status = 'A'",
            dialect="postgres",
        )
        self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

    def test_table_pushdown_extractor_does_not_push_struct_field_select_alias(self):
        ast = parse_one("SELECT meta.x AS x FROM a WHERE x = 1", dialect="duckdb")
        self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

    def test_table_pushdown_extractor_inner_join_on_does_not_push_to_nested_outer_join_nullable_table(self):
        with self.subTest("inner_join_parenthesized_left_join"):
            ast = parse_one(
                "SELECT * FROM a INNER JOIN (b LEFT JOIN c ON b.id = c.id) "
                "ON a.id = b.id AND c.x IS NULL"
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["c"].condition_sql)

        with self.subTest("inner_join_parenthesized_right_join"):
            ast = parse_one(
                "SELECT * FROM a INNER JOIN (b RIGHT JOIN c ON b.id = c.id) "
                "ON a.id = c.id AND b.x IS NULL"
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_does_not_leak_outer_scope_into_non_lateral_subquery_or_cte(self):
        with self.subTest("non_lateral_derived_table_struct_matching_outer_alias"):
            ast = parse_one(
                "SELECT * FROM users u "
                "JOIN (SELECT * FROM orders WHERE u.k = 'alpha') sub ON u.id = sub.uid"
            )
            ext = TablePushdownExtractor(ast)
            col_k = next(c for c in ast.find_all(exp.Column) if c.name == "k")
            self.assertIsNone(ext.get_table_for_column(col_k))
            res = {r.table_name: r for r in ext.extract()}
            self.assertEqual(res["orders"].condition_sql, "u.k = 'alpha'")

        with self.subTest("cte_struct_matching_main_query_alias"):
            ast = parse_one(
                "WITH c AS (SELECT * FROM orders WHERE u.k = 'alpha') "
                "SELECT * FROM users u JOIN c ON u.id = c.uid"
            )
            ext = TablePushdownExtractor(ast)
            col_k = next(c for c in ast.find_all(exp.Column) if c.name == "k")
            self.assertIsNone(ext.get_table_for_column(col_k))
            res = {r.table_name: r for r in ext.extract()}
            self.assertEqual(res["orders"].condition_sql, "u.k = 'alpha'")

        with self.subTest("non_lateral_derived_table_struct_matching_outer_cte_alias"):
            ast = parse_one(
                "WITH u AS (SELECT 1 AS id) "
                "SELECT * FROM u JOIN (SELECT * FROM orders WHERE u.k = 'alpha') sub ON u.id = sub.uid"
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertEqual(res["orders"].condition_sql, "u.k = 'alpha'")

    def test_table_pushdown_extractor_four_part_struct_respects_alias_precedence_and_non_physical_shadowing(self):
        with self.subTest("non_physical_alias_shadows_outer_physical_table"):
            ast = parse_one(
                "SELECT * FROM db.users sub "
                "WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS a) sub WHERE sub.a.b.c = 1)"
            )
            ext = TablePushdownExtractor(ast)
            col_c = next(c for c in ast.find_all(exp.Column) if c.name == "c")
            self.assertEqual(ext._resolve_column_target(col_c), (None, "none"))

        with self.subTest("explicit_alias_takes_precedence_over_unaliased_table_name"):
            ast = parse_one(
                "SELECT * FROM db1.t JOIN db2.other AS t ON db1.t.id = t.id "
                "WHERE t.meta.sub.k = 1"
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertEqual(res["other"].condition_sql, "meta.sub.k = 1")
            self.assertIsNone(res["t"].condition_sql)

    def test_table_pushdown_extractor_mysql_multi_table_delete_using_aliases_not_emitted(self):
        ast = parse_one(
            "DELETE FROM t1, t2 USING users t1 JOIN orders t2 ON t1.id = t2.uid WHERE t1.active = 0",
            read="mysql",
        )
        self.assertEqual(
            [r.table_name for r in TablePushdownExtractor(ast).extract()],
            ["users", "orders"],
        )

    def test_extract_main_table_resolves_parenthesized_join_inside_cte(self):
        with self.subTest("subquery_join_in_cte"):
            self.assertEqual(
                extract_main_table(
                    "WITH c AS (SELECT * FROM ((SELECT 1) x JOIN users u ON TRUE)) SELECT * FROM c"
                ),
                "users",
            )
        with self.subTest("table_func_join_in_cte"):
            self.assertEqual(
                extract_main_table(
                    "WITH c AS (SELECT * FROM (generate_series(1, 5) JOIN users u ON TRUE)) SELECT * FROM c"
                ),
                "users",
            )

    def test_table_pushdown_extractor_does_not_push_select_list_struct_alias(self):
        with self.subTest("aliased_struct_column"):
            ast = parse_one("SELECT meta AS m FROM orders WHERE m.k = 1", dialect="duckdb")
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)
        with self.subTest("aliased_struct_literal"):
            ast = parse_one("SELECT {'k': 1} AS m FROM orders WHERE m.k = 1", dialect="duckdb")
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

    def test_table_pushdown_extractor_parenthesized_join_non_physical_relation_shadows_outer_table(self):
        with self.subTest("parenthesized_subquery_shadows_outer_table"):
            ast = parse_one(
                "SELECT * FROM db.users sub "
                "WHERE EXISTS (SELECT 1 FROM ((SELECT id, x FROM b) sub JOIN a ON a.id = sub.id) WHERE sub.x = 1)"
            )
            ext = TablePushdownExtractor(ast)
            col_x = next(c for c in ast.find_all(exp.Column) if c.name == "x" and c.table == "sub")
            self.assertIsNone(ext.get_table_for_column(col_x))

        with self.subTest("parenthesized_cte_shadows_outer_table"):
            ast = parse_one(
                "WITH c AS (SELECT id, x FROM b) "
                "SELECT * FROM db.users c "
                "WHERE EXISTS (SELECT 1 FROM (c JOIN a ON a.id = c.id) WHERE c.x = 1)"
            )
            ext = TablePushdownExtractor(ast)
            col_x = next(c for c in ast.find_all(exp.Column) if c.name == "x" and c.table == "c")
            self.assertIsNone(ext.get_table_for_column(col_x))

        with self.subTest("parenthesized_subquery_shadows_outer_table_in_struct_ref"):
            ast = parse_one(
                "SELECT * FROM db.users sub "
                "WHERE EXISTS (SELECT 1 FROM ((SELECT id, meta FROM b) sub JOIN a ON a.id = sub.id) WHERE sub.meta.k = 1)"
            )
            ext = TablePushdownExtractor(ast)
            col_k = next(c for c in ast.find_all(exp.Column) if c.name == "k")
            self.assertEqual(ext._resolve_column_target(col_k), (None, "none"))

    def test_table_pushdown_extractor_unnest_and_lateral_view_column_aliases_shadow_outer_tables(self):
        with self.subTest("bigquery_unnest_alias"):
            ast = parse_one(
                "SELECT * FROM db.users t "
                "WHERE EXISTS (SELECT 1 FROM orders o, UNNEST(o.tags) AS t WHERE t.val = 'a')",
                dialect="bigquery",
            )
            ext = TablePushdownExtractor(ast)
            col = next(c for c in ast.find_all(exp.Column) if c.name == "val")
            self.assertIsNone(ext.get_table_for_column(col))

        with self.subTest("spark_lateral_view_column_alias"):
            ast = parse_one(
                "SELECT * FROM db.users tag "
                "WHERE EXISTS (SELECT 1 FROM orders o LATERAL VIEW EXPLODE(o.items) lv AS tag WHERE tag.price > 10)",
                dialect="spark",
            )
            ext = TablePushdownExtractor(ast)
            col = next(c for c in ast.find_all(exp.Column) if c.name == "price")
            self.assertIsNone(ext.get_table_for_column(col))

    def test_table_pushdown_extractor_ambiguous_inner_qualifier_does_not_fall_through_to_outer_scope(self):
        with self.subTest("single_qualifier_ambiguous_inner_tables"):
            ast = parse_one(
                "SELECT * FROM outer_db.t "
                "WHERE EXISTS (SELECT 1 FROM db1.t JOIN db2.t ON db1.t.id = db2.t.id WHERE t.x = 1)"
            )
            ext = TablePushdownExtractor(ast)
            col = next(c for c in ast.find_all(exp.Column) if c.name == "x")
            self.assertIsNone(ext.get_table_for_column(col))

        with self.subTest("db_qualified_ambiguous_inner_catalogs"):
            ast = parse_one(
                "SELECT * FROM db.t "
                "WHERE EXISTS (SELECT 1 FROM cat1.db.t JOIN cat2.db.t ON cat1.db.t.id = cat2.db.t.id WHERE db.t.x = 1)"
            )
            ext = TablePushdownExtractor(ast)
            col = next(c for c in ast.find_all(exp.Column) if c.name == "x")
            self.assertIsNone(ext.get_table_for_column(col))

        with self.subTest("struct_ref_ambiguous_inner_tables"):
            ast = parse_one(
                "SELECT * FROM outer_db.t "
                "WHERE EXISTS (SELECT 1 FROM db1.t JOIN db2.t ON db1.t.id = db2.t.id WHERE t.meta.k = 1)"
            )
            ext = TablePushdownExtractor(ast)
            col = next(c for c in ast.find_all(exp.Column) if c.name == "k")
            self.assertEqual(ext._resolve_column_target(col), (None, "none"))

    def test_table_pushdown_extractor_dml_target_not_dropped_as_cte(self):
        with self.subTest("delete"):
            ast = parse_one(
                "WITH t AS (SELECT id FROM src) DELETE FROM t WHERE t.active = FALSE",
                dialect="postgres",
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIn("t", res)
            self.assertEqual(res["t"].condition_sql, "active = FALSE")

        with self.subTest("update"):
            ast = parse_one(
                "WITH t AS (SELECT id FROM src) UPDATE t SET x = 1 WHERE t.active = FALSE",
                dialect="postgres",
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIn("t", res)
            self.assertEqual(res["t"].condition_sql, "active = FALSE")

        with self.subTest("insert"):
            ast = parse_one(
                "WITH t AS (SELECT id FROM src) INSERT INTO t SELECT * FROM t",
                dialect="postgres",
            )
            table_names = [r.table_name for r in TablePushdownExtractor(ast).extract()]
            self.assertIn("t", table_names)

    def test_table_pushdown_extractor_asof_join_does_not_push_where_or_later_on_to_rhs(self):
        with self.subTest("duckdb_asof_where"):
            ast = parse_one(
                "SELECT * FROM trades t ASOF JOIN quotes q ON t.sym = q.sym AND t.ts >= q.ts WHERE q.price > 100",
                dialect="duckdb",
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["q"].condition_sql)

        with self.subTest("clickhouse_asof_where"):
            ast = parse_one(
                "SELECT * FROM trades t ASOF JOIN quotes q ON t.sym = q.sym AND t.ts >= q.ts WHERE q.price > 100",
                dialect="clickhouse",
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["q"].condition_sql)

        with self.subTest("duckdb_asof_later_inner_join_on"):
            ast = parse_one(
                "SELECT * FROM trades t ASOF JOIN quotes q ON t.sym = q.sym AND t.ts >= q.ts "
                "INNER JOIN meta m ON q.id = m.id AND q.price > 100",
                dialect="duckdb",
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["q"].condition_sql)

        with self.subTest("duckdb_parenthesized_asof_from"):
            ast = parse_one(
                "SELECT * FROM (trades t ASOF JOIN quotes q ON t.sym = q.sym AND t.ts >= q.ts) WHERE q.price > 100",
                dialect="duckdb",
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["q"].condition_sql)

    def test_table_pushdown_extractor_asof_join_on_does_not_push_to_lhs(self):
        with self.subTest("snowflake_asof_on"):
            ast = parse_one(
                "SELECT * FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) "
                "ON t.sym = q.sym AND t.qty > 10",
                dialect="snowflake",
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["t"].condition_sql)

        with self.subTest("duckdb_asof_on"):
            ast = parse_one(
                "SELECT * FROM trades t ASOF JOIN quotes q ON t.sym = q.sym AND t.ts >= q.ts AND t.qty > 10",
                dialect="duckdb",
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["t"].condition_sql)

    def test_table_pushdown_extractor_does_not_push_where_past_join_attached_pivot(self):
        ast = parse_one(
            "SELECT * FROM sales s JOIN regions r ON s.rid = r.id "
            "PIVOT (SUM(amount) FOR yr IN (2024, 2025)) WHERE r.name = 'US'",
            dialect="duckdb",
        )
        res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
        self.assertIsNone(res["r"].condition_sql)

    def test_table_pushdown_extractor_does_not_push_where_past_match_recognize(self):
        with self.subTest("snowflake_measures_filter"):
            ast = parse_one(
                "SELECT * FROM stocks MATCH_RECOGNIZE (ORDER BY ts MEASURES FIRST(price) AS p "
                "PATTERN (A+) DEFINE A AS price > 10) WHERE p > 20",
                dialect="snowflake",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("trino_base_col_filter"):
            ast = parse_one(
                "SELECT * FROM stocks MATCH_RECOGNIZE (ORDER BY ts MEASURES FIRST(price) AS p "
                "PATTERN (A+) DEFINE A AS price > 10) WHERE symbol = 'AAPL'",
                dialect="trino",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

    def test_table_pushdown_extractor_does_not_push_where_before_oracle_connect_by(self):
        ast = parse_one(
            "SELECT * FROM emp WHERE dept = 10 START WITH mgr IS NULL CONNECT BY PRIOR empno = mgr",
            dialect="oracle",
        )
        self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

    def test_table_pushdown_extractor_does_not_push_where_to_oracle_outer_join_mark_table(self):
        ast = parse_one("SELECT * FROM a, b WHERE a.id = b.id(+) AND b.x IS NULL", dialect="oracle")
        res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
        self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_non_physical_column_aliases_shadow_outer_tables(self):
        cases = [
            (
                "values_col_alias",
                "SELECT * FROM db.users val WHERE EXISTS (SELECT 1 FROM orders o JOIN (VALUES ({'x': 1})) AS v(val) ON TRUE WHERE val.x = 1)",
            ),
            (
                "subquery_col_alias",
                "SELECT * FROM db.users val WHERE EXISTS (SELECT 1 FROM orders o JOIN (SELECT {'x': 1}) AS sub(val) ON TRUE WHERE val.x = 1)",
            ),
            (
                "table_func_col_alias",
                "SELECT * FROM db.users val WHERE EXISTS (SELECT 1 FROM orders o JOIN generate_series(1, 5) AS gs(val) ON TRUE WHERE val.x = 1)",
            ),
        ]
        for label, sql in cases:
            with self.subTest(label):
                ast = parse_one(sql, dialect="duckdb")
                ext = TablePushdownExtractor(ast)
                col = next(c for c in ast.find_all(exp.Column) if c.name == "x")
                self.assertIsNone(ext.get_table_for_column(col))

    def test_extract_main_table_set_operation_ignores_unused_cte_and_where_subquery(self):
        with self.subTest("unused_cte_union"):
            with self.assertRaises(ValueError):
                extract_main_table(
                    "WITH c AS (SELECT * FROM real_tbl) SELECT 1 UNION ALL SELECT 2",
                    dialect="postgres",
                )
        with self.subTest("where_subquery_union"):
            with self.assertRaises(ValueError):
                extract_main_table(
                    "SELECT 1 UNION ALL SELECT 2 WHERE EXISTS (SELECT 1 FROM users)",
                    dialect="postgres",
                )

    def test_extract_main_table_preserves_four_part_and_empty_schema_table_names(self):
        with self.subTest("tsql_empty_schema"):
            self.assertEqual(
                extract_main_table("SELECT * FROM mydb..users", dialect="tsql"),
                "mydb..users",
            )
        with self.subTest("four_part_name"):
            self.assertEqual(
                extract_main_table("SELECT * FROM a.b.c.d", dialect="postgres"),
                "a.b.c.d",
            )

    def test_extract_main_table_resolves_lateral_and_cross_apply_inside_cte(self):
        with self.subTest("postgres_lateral"):
            self.assertEqual(
                extract_main_table(
                    "WITH c AS (SELECT * FROM (SELECT 1) s, LATERAL (SELECT * FROM users) l) SELECT * FROM c",
                    dialect="postgres",
                ),
                "users",
            )
        with self.subTest("tsql_cross_apply"):
            self.assertEqual(
                extract_main_table(
                    "WITH c AS (SELECT * FROM (SELECT 1) s CROSS APPLY (SELECT * FROM users) l) SELECT * FROM c",
                    dialect="tsql",
                ),
                "users",
            )

    def test_extract_main_table_ignores_non_relation_subqueries_inside_derived_tables_and_join_on(self):
        with self.subTest("from_subquery_where_exists"):
            with self.assertRaises(ValueError):
                extract_main_table(
                    "SELECT * FROM (SELECT 1 WHERE EXISTS (SELECT 1 FROM users)) sub",
                    dialect="postgres",
                )
        with self.subTest("from_subquery_scalar_select"):
            with self.assertRaises(ValueError):
                extract_main_table(
                    "SELECT * FROM (SELECT (SELECT COUNT(*) FROM users) AS cnt) sub",
                    dialect="postgres",
                )
        with self.subTest("join_on_exists"):
            with self.assertRaises(ValueError):
                extract_main_table(
                    "SELECT * FROM (SELECT 1 AS id) a JOIN (SELECT 1 AS id) b ON EXISTS (SELECT 1 FROM users)",
                    dialect="postgres",
                )

    def test_table_pushdown_extractor_does_not_push_positional_table_column_aliases(self):
        with self.subTest("qualified_renamed_col"):
            ast = parse_one("SELECT * FROM users AS u(b, a) WHERE u.a = 1", dialect="postgres")
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("unqualified_renamed_col"):
            ast = parse_one("SELECT * FROM users AS u(renamed_id) WHERE renamed_id = 1", dialect="postgres")
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("joined_table_col_alias"):
            ast = parse_one(
                "SELECT * FROM users AS u(uid, uname) JOIN orders o ON u.uid = o.user_id WHERE u.uname = 'Bob'",
                dialect="postgres",
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["u"].condition_sql)

    def test_table_pushdown_extractor_does_not_push_past_parenthesized_pivot_unpivot_or_tablesample(self):
        with self.subTest("paren_pivot"):
            ast = parse_one(
                'SELECT * FROM (sales) PIVOT (SUM(amount) FOR yr IN (2024, 2025)) WHERE "2024" > 100',
                dialect="duckdb",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("paren_unpivot"):
            ast = parse_one(
                "SELECT * FROM (sales) UNPIVOT (val FOR q IN (q1, q2)) WHERE val > 100",
                dialect="duckdb",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("paren_join_pivot"):
            ast = parse_one(
                "SELECT * FROM (sales s JOIN regions r ON s.rid = r.id) PIVOT (SUM(amount) FOR yr IN (2024, 2025)) WHERE r.name = 'US'",
                dialect="duckdb",
            )
            res = {r.alias: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["r"].condition_sql)

        with self.subTest("paren_tablesample"):
            ast = parse_one(
                "SELECT * FROM (users) TABLESAMPLE BERNOULLI (10) WHERE status = 'A'",
                dialect="postgres",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("join_paren_tablesample"):
            ast = parse_one(
                "SELECT * FROM a JOIN (b) TABLESAMPLE BERNOULLI (10) ON a.id = b.id WHERE b.x = 1",
                dialect="postgres",
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_does_not_push_across_positional_join(self):
        with self.subTest("positional_join_where"):
            ast = parse_one(
                "SELECT * FROM a POSITIONAL JOIN b WHERE a.x = 1 AND b.y = 2",
                dialect="duckdb",
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["a"].condition_sql)
            self.assertIsNone(res["b"].condition_sql)

        with self.subTest("positional_join_nested_from"):
            ast = parse_one(
                "SELECT * FROM (a POSITIONAL JOIN b) INNER JOIN c ON a.id = c.id WHERE a.x = 1 AND b.y = 2",
                dialect="duckdb",
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["a"].condition_sql)
            self.assertIsNone(res["b"].condition_sql)

        with self.subTest("positional_join_later_inner_join_on"):
            ast = parse_one(
                "SELECT * FROM a POSITIONAL JOIN b INNER JOIN c ON a.id = c.id AND b.y = 2",
                dialect="duckdb",
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_handles_clickhouse_array_join_and_snowflake_table_flatten(self):
        with self.subTest("clickhouse_array_join_alias"):
            ast = parse_one(
                "SELECT * FROM users ARRAY JOIN tags AS tag WHERE tag = 'vip'",
                dialect="clickhouse",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("clickhouse_left_array_join"):
            ast = parse_one(
                "SELECT * FROM users LEFT ARRAY JOIN tags AS tag WHERE tag IS NULL",
                dialect="clickhouse",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("clickhouse_array_join_shadowed_col"):
            ast = parse_one(
                "SELECT * FROM users ARRAY JOIN tags WHERE tags = 'vip'",
                dialect="clickhouse",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("snowflake_table_flatten_where"):
            ast = parse_one(
                "SELECT * FROM users u, TABLE(FLATTEN(input => u.tags)) f WHERE f.value = 'vip' AND value = 'vip'",
                dialect="snowflake",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("snowflake_table_flatten_shadows_outer_alias"):
            ast = parse_one(
                "SELECT * FROM db.other f WHERE EXISTS (SELECT 1 FROM users u, TABLE(FLATTEN(input => u.tags)) f WHERE f.value = 'vip')",
                dialect="snowflake",
            )
            ext = TablePushdownExtractor(ast)
            col = next(c for c in ast.find_all(exp.Column) if c.name == "value")
            self.assertIsNone(ext.get_table_for_column(col))

    def test_table_pushdown_extractor_strips_parenthesized_table_alias(self):
        ast = parse_one("SELECT * FROM (users) AS u WHERE u.status = 'A'", dialect="postgres")
        res = TablePushdownExtractor(ast).extract()
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].alias, "u")
        self.assertEqual(res[0].condition_sql, "status = 'A'")

    def test_table_pushdown_extractor_does_not_push_oracle_rownum_pseudocolumn(self):
        with self.subTest("rownum_only"):
            ast = parse_one("SELECT * FROM users WHERE ROWNUM <= 10", dialect="oracle")
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

        with self.subTest("rownum_with_filter"):
            ast = parse_one("SELECT * FROM users WHERE status = 'A' AND ROWNUM <= 10", dialect="oracle")
            self.assertEqual(TablePushdownExtractor(ast).extract()[0].condition_sql, "status = 'A'")

    def test_extract_main_table_ignores_non_relation_subqueries_in_parenthesized_top_level_query(self):
        with self.subTest("parenthesized_where_exists"):
            with self.assertRaises(ValueError):
                extract_main_table(
                    "(SELECT 1 WHERE EXISTS (SELECT 1 FROM users))",
                    dialect="postgres",
                )
        with self.subTest("parenthesized_scalar_select"):
            with self.assertRaises(ValueError):
                extract_main_table(
                    "(SELECT (SELECT COUNT(*) FROM users) AS cnt)",
                    dialect="postgres",
                )

    def test_extract_main_table_handles_clickhouse_final(self):
        with self.subTest("direct_final"):
            self.assertEqual(
                extract_main_table("SELECT * FROM users FINAL", dialect="clickhouse"),
                "users",
            )
        with self.subTest("cte_with_final"):
            self.assertEqual(
                extract_main_table(
                    "WITH c AS (SELECT * FROM users FINAL) SELECT * FROM c",
                    dialect="clickhouse",
                ),
                "users",
            )

    def test_table_pushdown_extractor_does_not_push_where_past_clickhouse_final(self):
        with self.subTest("single_table_final"):
            ast = parse_one("SELECT * FROM users FINAL WHERE status = 'A'", dialect="clickhouse")
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)
        with self.subTest("joined_table_final"):
            ast = parse_one(
                "SELECT * FROM a JOIN b FINAL ON a.id = b.id WHERE a.x = 1 AND b.y = 2",
                dialect="clickhouse",
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertEqual(res["a"].condition_sql, "x = 1")
            self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_does_not_push_qualified_clickhouse_array_join_column(self):
        with self.subTest("inner_array_join_qualified"):
            ast = parse_one(
                "SELECT * FROM users u ARRAY JOIN u.tags WHERE u.tags = 'vip'",
                dialect="clickhouse",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)
        with self.subTest("left_array_join_qualified_null"):
            ast = parse_one(
                "SELECT * FROM users u LEFT ARRAY JOIN u.tags WHERE u.tags IS NULL",
                dialect="clickhouse",
            )
            self.assertIsNone(TablePushdownExtractor(ast).extract()[0].condition_sql)

    def test_table_pushdown_extractor_clickhouse_any_join_does_not_push_where_or_later_on_to_rhs(self):
        with self.subTest("any_inner_join_where"):
            ast = parse_one(
                "SELECT * FROM a ANY INNER JOIN b ON a.id = b.id WHERE b.x = 1",
                dialect="clickhouse",
            )
            self.assertIsNone({r.table_name: r for r in TablePushdownExtractor(ast).extract()}["b"].condition_sql)
        with self.subTest("any_join_where"):
            ast = parse_one(
                "SELECT * FROM a ANY JOIN b ON a.id = b.id WHERE b.x = 1",
                dialect="clickhouse",
            )
            self.assertIsNone({r.table_name: r for r in TablePushdownExtractor(ast).extract()}["b"].condition_sql)
        with self.subTest("any_inner_join_later_on"):
            ast = parse_one(
                "SELECT * FROM a ANY INNER JOIN b ON a.id = b.id INNER JOIN c ON a.id = c.id AND b.x = 1",
                dialect="clickhouse",
            )
            self.assertIsNone({r.table_name: r for r in TablePushdownExtractor(ast).extract()}["b"].condition_sql)
        with self.subTest("parenthesized_any_join_where"):
            ast = parse_one(
                "SELECT * FROM (a ANY INNER JOIN b ON a.id = b.id) WHERE b.x = 1",
                dialect="clickhouse",
            )
            self.assertIsNone({r.table_name: r for r in TablePushdownExtractor(ast).extract()}["b"].condition_sql)

    def test_dml_parenthesized_alias_target_resolved_in_extract_main_table_and_pushdown(self):
        with self.subTest("tsql_update_paren_alias"):
            self.assertEqual(
                extract_main_table("UPDATE u SET u.v = 1 FROM (users) AS u WHERE u.x = 1", dialect="tsql"),
                "users",
            )
            ast = parse_one("UPDATE u SET u.v = 1 FROM (users) AS u WHERE u.x = 1", dialect="tsql")
            self.assertEqual([r.table_name for r in TablePushdownExtractor(ast).extract()], ["users"])

        with self.subTest("mysql_delete_paren_alias"):
            self.assertEqual(
                extract_main_table(
                    "DELETE u FROM (users) AS u JOIN orders o ON u.id = o.uid WHERE u.status = 'A'",
                    dialect="mysql",
                ),
                "users",
            )
            ast = parse_one(
                "DELETE u FROM (users) AS u JOIN orders o ON u.id = o.uid WHERE u.status = 'A'",
                dialect="mysql",
            )
            res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
            self.assertEqual(res["users"].alias, "u")
            self.assertEqual(res["users"].condition_sql, "status = 'A'")

        with self.subTest("mysql_delete_using_paren_alias"):
            self.assertEqual(
                extract_main_table(
                    "DELETE FROM u USING (users) AS u JOIN orders o ON u.id = o.uid WHERE u.status = 'A'",
                    dialect="mysql",
                ),
                "users",
            )
            ast = parse_one(
                "DELETE FROM u USING (users) AS u JOIN orders o ON u.id = o.uid WHERE u.status = 'A'",
                dialect="mysql",
            )
            self.assertEqual([r.table_name for r in TablePushdownExtractor(ast).extract()], ["users", "orders"])

    def test_table_pushdown_extractor_unnest_offset_and_ordinality_shadow_outer_tables(self):
        with self.subTest("bigquery_unnest_with_offset"):
            ast = parse_one(
                "SELECT * FROM db.users pos "
                "WHERE EXISTS (SELECT 1 FROM orders o, UNNEST(o.tags) AS tag WITH OFFSET AS pos WHERE pos.x = 1)",
                dialect="bigquery",
            )
            ext = TablePushdownExtractor(ast)
            col = next(c for c in ast.find_all(exp.Column) if c.name == "x")
            self.assertIsNone(ext.get_table_for_column(col))

        with self.subTest("postgres_unnest_with_ordinality"):
            ast = parse_one(
                "SELECT * FROM db.users ord "
                "WHERE EXISTS (SELECT 1 FROM orders o, UNNEST(o.tags) WITH ORDINALITY AS t(tag, ord) WHERE ord.x = 1)",
                dialect="postgres",
            )
            ext = TablePushdownExtractor(ast)
            col = next(c for c in ast.find_all(exp.Column) if c.name == "x")
            self.assertIsNone(ext.get_table_for_column(col))

    def test_table_pushdown_extractor_parenthesized_non_physical_wrapper_aliases_shadow_outer_tables(self):
        cases = (
            (
                "parenthesized_cte_alias",
                "WITH c AS (SELECT 1 AS x) SELECT * FROM db.users sub "
                "WHERE EXISTS (SELECT 1 FROM (c) AS sub WHERE sub.x = 1)",
                None,
                "x",
            ),
            (
                "parenthesized_cte_alias_struct_ref",
                "WITH c AS (SELECT 1 AS x) SELECT * FROM db.users sub "
                "WHERE EXISTS (SELECT 1 FROM (c) AS sub WHERE sub.meta.k = 1)",
                None,
                "k",
            ),
            (
                "parenthesized_table_func_wrapper_alias_and_col_alias",
                "SELECT * FROM db.users gs "
                "WHERE EXISTS (SELECT 1 FROM (generate_series(1, 5)) AS gs(val) WHERE gs.x = 1)",
                "postgres",
                "x",
            ),
            (
                "double_parenthesized_subquery_alias",
                "SELECT * FROM db.users sub "
                "WHERE EXISTS (SELECT 1 FROM ((SELECT 1 AS id, 2 AS x)) AS sub WHERE sub.x = 1)",
                None,
                "x",
            ),
            (
                "parenthesized_unnest_alias",
                "SELECT * FROM db.users tag "
                "WHERE EXISTS (SELECT 1 FROM orders o, (UNNEST(o.tags)) AS tag WHERE tag.x = 1)",
                "postgres",
                "x",
            ),
        )
        for label, sql, dialect, col_name in cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect=dialect)
                ext = TablePushdownExtractor(ast)
                col = next(c for c in ast.find_all(exp.Column) if c.name == col_name)
                if col.db or col.catalog:
                    self.assertEqual(ext._resolve_column_target(col), (None, "none"))
                else:
                    self.assertIsNone(ext.get_table_for_column(col))

    def test_table_pushdown_extractor_cte_column_aliases_shadow_outer_tables(self):
        ast = parse_one(
            "WITH c(val) AS (SELECT {'x': 1}) SELECT * FROM db.users val "
            "WHERE EXISTS (SELECT 1 FROM c JOIN a ON a.id = c.val WHERE val.x = 1)",
            dialect="duckdb",
        )
        ext = TablePushdownExtractor(ast)
        col = next(c for c in ast.find_all(exp.Column) if c.name == "x")
        self.assertIsNone(ext.get_table_for_column(col))

    def test_table_pushdown_extractor_does_not_push_clickhouse_array_join_struct_field_predicates(self):
        cases = (
            (
                "inner_array_join_struct_field",
                "SELECT * FROM db.users u ARRAY JOIN u.tags WHERE u.tags.k = 'x'",
                "users",
            ),
            (
                "left_array_join_struct_field_null",
                "SELECT * FROM db.users u LEFT ARRAY JOIN u.tags WHERE u.tags.k IS NULL",
                "users",
            ),
            (
                "nested_array_join_struct_field",
                "SELECT * FROM db.users u ARRAY JOIN u.meta.tags WHERE u.meta.tags.k = 'x'",
                "users",
            ),
            (
                "joined_table_array_join_struct_field",
                "SELECT * FROM db.users u JOIN orders o ON u.id = o.uid "
                "ARRAY JOIN o.items WHERE o.items.price > 10",
                "orders",
            ),
        )
        for label, sql, table_name in cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect="clickhouse")
                res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
                self.assertIsNone(res[table_name].condition_sql)

    def test_table_pushdown_extractor_clickhouse_any_join_on_does_not_push_to_rhs(self):
        cases = (
            ("any_inner_join_on", "SELECT * FROM a ANY INNER JOIN b ON a.id = b.id AND b.x = 1"),
            ("any_left_join_on", "SELECT * FROM a ANY LEFT JOIN b ON a.id = b.id AND b.x = 1"),
            ("global_any_left_join_on", "SELECT * FROM a GLOBAL ANY LEFT JOIN b ON a.id = b.id AND b.x = 1"),
        )
        for label, sql in cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect="clickhouse")
                res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
                self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_clickhouse_inner_any_join_does_not_push_to_rhs(self):
        cases = (
            ("inner_any_where", "SELECT * FROM a INNER ANY JOIN b ON a.id = b.id WHERE b.x = 1"),
            ("inner_any_on", "SELECT * FROM a INNER ANY JOIN b ON a.id = b.id AND b.x = 1"),
            ("global_inner_any_where", "SELECT * FROM a GLOBAL INNER ANY JOIN b ON a.id = b.id WHERE b.x = 1"),
            ("global_inner_any_on", "SELECT * FROM a GLOBAL INNER ANY JOIN b ON a.id = b.id AND b.x = 1"),
            ("parenthesized_inner_any_where", "SELECT * FROM (a INNER ANY JOIN b ON a.id = b.id) WHERE b.x = 1"),
            (
                "inner_any_later_on",
                "SELECT * FROM a INNER ANY JOIN b ON a.id = b.id INNER JOIN c ON a.id = c.id AND b.x = 1",
            ),
        )
        for label, sql in cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect="clickhouse")
                res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
                self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_clickhouse_inner_asof_join_safety(self):
        rhs_cases = (
            (
                "inner_asof_where",
                "SELECT * FROM a INNER ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts WHERE b.price > 100",
            ),
            (
                "global_inner_asof_where",
                "SELECT * FROM a GLOBAL INNER ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts WHERE b.price > 100",
            ),
            (
                "parenthesized_inner_asof_where",
                "SELECT * FROM (a INNER ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts) WHERE b.price > 100",
            ),
            (
                "inner_asof_later_on",
                "SELECT * FROM a INNER ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts "
                "INNER JOIN c ON b.id = c.id AND b.price > 100",
            ),
        )
        for label, sql in rhs_cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect="clickhouse")
                res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
                self.assertIsNone(res["b"].condition_sql)

        lhs_cases = (
            (
                "inner_asof_on_lhs",
                "SELECT * FROM a INNER ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts AND a.qty > 10",
            ),
            (
                "global_inner_asof_on_lhs",
                "SELECT * FROM a GLOBAL INNER ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts AND a.qty > 10",
            ),
        )
        for label, sql in lhs_cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect="clickhouse")
                res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
                self.assertIsNone(res["a"].condition_sql)

    def test_table_pushdown_extractor_bare_anti_join_does_not_push_where_or_later_on_to_rhs(self):
        cases = (
            ("bare_anti_where", "SELECT * FROM a ANTI JOIN b ON a.id = b.id WHERE b.x = 1"),
            (
                "bare_anti_later_on",
                "SELECT * FROM a ANTI JOIN b ON a.id = b.id INNER JOIN c ON a.id = c.id AND b.x = 1",
            ),
            ("parenthesized_bare_anti_where", "SELECT * FROM (a ANTI JOIN b ON a.id = b.id) WHERE b.x = 1"),
        )
        for label, sql in cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect="clickhouse")
                res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
                self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_does_not_push_deeply_nested_clickhouse_array_join_column(self):
        cases = (
            (
                "dot_array_join_direct",
                "SELECT * FROM db.users u ARRAY JOIN u.a.b.c.tags WHERE u.a.b.c.tags = 'vip'",
            ),
            (
                "dot_array_join_struct_field",
                "SELECT * FROM db.users u ARRAY JOIN u.a.b.c.tags WHERE u.a.b.c.tags.k = 'vip'",
            ),
            (
                "dot_left_array_join_null",
                "SELECT * FROM db.users u LEFT ARRAY JOIN u.a.b.c.tags WHERE u.a.b.c.tags IS NULL",
            ),
        )
        for label, sql in cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect="clickhouse")
                res = {r.table_name: r for r in TablePushdownExtractor(ast).extract()}
                self.assertIsNone(res["users"].condition_sql)

    def test_table_pushdown_extractor_four_part_table_names_distinguish_schema_and_qualifier(self):
        with self.subTest("ambiguous_leaf_qualifier"):
            ast = parse_one(
                "SELECT * FROM srv.cat.db1.tbl JOIN srv.cat.db2.tbl "
                "ON srv.cat.db1.tbl.id = srv.cat.db2.tbl.id WHERE tbl.x = 1",
                dialect="tsql",
            )
            res = TablePushdownExtractor(ast).extract()
            self.assertTrue(all(r.condition_sql is None for r in res))

        with self.subTest("wrong_schema_qualifier_cat"):
            ast = parse_one("SELECT * FROM srv.cat.db1.tbl WHERE cat.tbl.x = 1", dialect="tsql")
            res = TablePushdownExtractor(ast).extract()
            self.assertIsNone(res[0].condition_sql)

        with self.subTest("valid_schema_qualifier_db1"):
            ast = parse_one("SELECT * FROM srv.cat.db1.tbl WHERE db1.tbl.x = 1", dialect="tsql")
            res = TablePushdownExtractor(ast).extract()
            self.assertEqual(res[0].condition_sql, "x = 1")

        with self.subTest("valid_full_four_part_qualifier"):
            ast = parse_one("SELECT * FROM srv.cat.db1.tbl WHERE srv.cat.db1.tbl.x = 1", dialect="tsql")
            res = TablePushdownExtractor(ast).extract()
            self.assertEqual(res[0].condition_sql, "x = 1")

    def test_table_pushdown_extractor_tvf_column_definitions_shadow_outer_tables(self):
        cases = (
            (
                "tsql_openjson",
                "tsql",
                "SELECT * FROM db.other val WHERE EXISTS "
                "(SELECT 1 FROM users u CROSS APPLY OPENJSON(u.data) WITH (val INT '$.val') AS j WHERE val.x = 1)",
            ),
            (
                "postgres_json_table",
                "postgres",
                "SELECT * FROM db.other val WHERE EXISTS "
                "(SELECT 1 FROM users u, JSON_TABLE(u.data, '$[*]' COLUMNS (val INT PATH '$.val')) AS jt WHERE val.x = 1)",
            ),
            (
                "mysql_json_table",
                "mysql",
                "SELECT * FROM db.other val WHERE EXISTS "
                "(SELECT 1 FROM users u JOIN JSON_TABLE(u.data, '$[*]' COLUMNS (val INT PATH '$.val')) AS jt ON TRUE WHERE val.x = 1)",
            ),
            (
                "postgres_json_table_nested",
                "postgres",
                "SELECT * FROM db.other val WHERE EXISTS "
                "(SELECT 1 FROM users u, JSON_TABLE(u.data, '$[*]' COLUMNS "
                "(NESTED PATH '$.items[*]' COLUMNS (val INT PATH '$.v'))) AS jt WHERE val.x = 1)",
            ),
            (
                "postgres_xmltable",
                "postgres",
                "SELECT * FROM db.other val WHERE EXISTS "
                "(SELECT 1 FROM users u, XMLTABLE('/root/item' PASSING u.doc COLUMNS val INT PATH '@v') AS xt WHERE val.x = 1)",
            ),
        )
        for label, dialect, sql in cases:
            with self.subTest(label=label):
                ast = parse_one(sql, dialect=dialect)
                ext = TablePushdownExtractor(ast)
                inner_where = list(ast.find_all(exp.Where))[-1]
                col = inner_where.find(exp.Column)
                self.assertIsNone(ext.get_table_for_column(col))

    def test_table_pushdown_extractor_four_part_root_boolean_column_strips_table_qualifier(self):
        cases = (
            ("where_root_dot", "SELECT * FROM srv.cat.db1.tbl WHERE srv.cat.db1.tbl.is_active", "is_active"),
            ("where_paren_dot", "SELECT * FROM srv.cat.db1.tbl WHERE (srv.cat.db1.tbl.is_active)", "is_active"),
            (
                "where_and_dot",
                "SELECT * FROM srv.cat.db1.tbl WHERE srv.cat.db1.tbl.is_active AND srv.cat.db1.tbl.x = 1",
                "is_active AND x = 1",
            ),
            (
                "join_on_root_dot",
                "SELECT * FROM a JOIN srv.cat.db1.tbl ON a.id = srv.cat.db1.tbl.id AND srv.cat.db1.tbl.is_active",
                "is_active",
            ),
        )
        for label, sql, expected in cases:
            with self.subTest(label=label):
                res = {r.table_name: r for r in TablePushdownExtractor(parse_one(sql, dialect="tsql")).extract()}
                self.assertEqual(res["tbl"].condition_sql, expected)

    def test_table_pushdown_extractor_bare_semi_join_does_not_push_where_or_later_on_to_rhs(self):
        cases = (
            ("bare_semi_where", "SELECT * FROM a SEMI JOIN b ON a.id = b.id WHERE b.y = 2"),
            ("global_semi_where", "SELECT * FROM a GLOBAL SEMI JOIN b ON a.id = b.id WHERE b.y = 2"),
            ("parenthesized_semi_where", "SELECT * FROM (a SEMI JOIN b ON a.id = b.id) WHERE b.y = 2"),
            (
                "bare_semi_later_on",
                "SELECT * FROM a SEMI JOIN b ON a.id = b.id INNER JOIN c ON a.id = c.id AND b.y = 2",
            ),
        )
        for label, sql in cases:
            with self.subTest(label=label):
                res = {r.table_name: r for r in TablePushdownExtractor(parse_one(sql, dialect="clickhouse")).extract()}
                self.assertIsNone(res["b"].condition_sql)

    def test_mysql_multi_table_delete_unqualified_target_matches_schema_qualified_source(self):
        with self.subTest("delete_from_extract_main_table"):
            self.assertEqual(
                extract_main_table(
                    "DELETE t1 FROM db1.t1 JOIN db2.t2 ON t1.id = t2.id WHERE t1.x = 1",
                    dialect="mysql",
                ),
                "db1.t1",
            )

        with self.subTest("delete_using_extract_main_table_and_pushdown"):
            q = "DELETE FROM t1 USING db1.t1 JOIN db2.t2 ON t1.id = t2.id WHERE t1.x = 1"
            self.assertEqual(extract_main_table(q, dialect="mysql"), "db1.t1")
            res = TablePushdownExtractor(parse_one(q, dialect="mysql")).extract()
            self.assertEqual([r.table_name for r in res], ["t1", "t2"])
            self.assertEqual(res[0].condition_sql, "x = 1")

        with self.subTest("delete_using_multiple_targets"):
            q = "DELETE FROM t1, t2 USING db1.t1 JOIN db2.t2 ON t1.id = t2.id WHERE t1.x = 1"
            res = TablePushdownExtractor(parse_one(q, dialect="mysql")).extract()
            self.assertEqual([r.table_name for r in res], ["t1", "t2"])
            self.assertEqual(res[0].condition_sql, "x = 1")

    def test_table_pushdown_extractor_oracle_outer_join_mark_on_dot_expression(self):
        cases = (
            (
                "four_part_table_join_mark",
                "SELECT * FROM a, srv.cat.db1.b WHERE a.id = srv.cat.db1.b.id(+) AND srv.cat.db1.b.x IS NULL",
            ),
            (
                "deep_struct_join_mark",
                "SELECT * FROM a, b WHERE a.id = b.m.n.p.id(+) AND b.x IS NULL",
            ),
        )
        for label, sql in cases:
            with self.subTest(label=label):
                res = {r.table_name: r for r in TablePushdownExtractor(parse_one(sql, dialect="oracle")).extract()}
                self.assertIsNone(res["b"].condition_sql)

    def test_table_pushdown_extractor_delete_from_cte_does_not_emit_cte_as_physical_table(self):
        for dialect in ("mysql", "tsql"):
            with self.subTest(label=f"{dialect}_delete_from_cte_join_target"):
                sql = (
                    "WITH bad_ids AS (SELECT id FROM logs WHERE err = 1) "
                    "DELETE t FROM bad_ids JOIN target t ON bad_ids.id = t.id "
                    "WHERE bad_ids.id > 10 AND x = 1"
                )
                res = TablePushdownExtractor(parse_one(sql, dialect=dialect)).extract()
                self.assertEqual([r.table_name for r in res], ["target", "logs"])
                by_name = {r.table_name: r for r in res}
                self.assertIsNone(by_name["target"].condition_sql)
                self.assertEqual(by_name["logs"].condition_sql, "err = 1")

        with self.subTest(label="tsql_delete_from_aliased_cte"):
            sql = "WITH c AS (SELECT * FROM db1.users) DELETE u FROM c u WHERE u.x = 1"
            res = TablePushdownExtractor(parse_one(sql, dialect="tsql")).extract()
            self.assertEqual([r.table_name for r in res], ["users"])
            self.assertIsNone(res[0].condition_sql)

    def test_table_pushdown_extractor_dml_non_table_first_relation_is_treated_as_relation_in_scope(self):
        for dialect in ("mysql", "tsql"):
            with self.subTest(label=f"{dialect}_delete_from_subquery_join_target"):
                sql = (
                    "DELETE t FROM (SELECT id, x FROM src WHERE active = 1) sub "
                    "JOIN target t ON sub.id = t.id WHERE x = 1 AND sub.id > 0"
                )
                res = {r.table_name: r for r in TablePushdownExtractor(parse_one(sql, dialect=dialect)).extract()}
                self.assertIsNone(res["target"].condition_sql)
                self.assertEqual(res["src"].condition_sql, "active = 1")

        with self.subTest(label="tsql_delete_from_tvf_join_target"):
            sql = "DELETE t FROM GENERATE_SERIES(1, 10) AS g(id) JOIN target t ON g.id = t.id WHERE id = 5"
            res = {r.table_name: r for r in TablePushdownExtractor(parse_one(sql, dialect="tsql")).extract()}
            self.assertIsNone(res["target"].condition_sql)

        with self.subTest(label="mysql_update_subquery_join_target"):
            sql = (
                "UPDATE (SELECT id, x FROM src WHERE active = 1) sub "
                "JOIN target t ON t.id = sub.id SET t.v = 1 WHERE x = 1 AND sub.x = 2"
            )
            res = {r.table_name: r for r in TablePushdownExtractor(parse_one(sql, dialect="mysql")).extract()}
            self.assertIsNone(res["target"].condition_sql)
            self.assertEqual(res["src"].condition_sql, "active = 1")

    def test_dml_alias_target_referencing_subquery_or_cte_resolves_to_underlying_table(self):
        with self.subTest(label="tsql_update_subquery_alias"):
            q = "UPDATE u SET u.v = 1 FROM (SELECT * FROM db1.users) u WHERE u.x = 1"
            self.assertEqual(extract_main_table(q, dialect="tsql"), "db1.users")
            self.assertEqual(
                [r.table_name for r in TablePushdownExtractor(parse_one(q, dialect="tsql")).extract()],
                ["users"],
            )

        with self.subTest(label="mysql_delete_using_subquery_alias"):
            q = "DELETE FROM u USING (SELECT * FROM db1.users) u WHERE u.x = 1"
            self.assertEqual(extract_main_table(q, dialect="mysql"), "db1.users")
            self.assertEqual(
                [r.table_name for r in TablePushdownExtractor(parse_one(q, dialect="mysql")).extract()],
                ["users"],
            )

        with self.subTest(label="tsql_delete_from_subquery_alias"):
            q = "DELETE u FROM (SELECT TOP 10 * FROM db1.users ORDER BY id) u WHERE u.x = 1"
            self.assertEqual(extract_main_table(q, dialect="tsql"), "db1.users")

        with self.subTest(label="tsql_update_cte_alias"):
            q = "WITH c AS (SELECT * FROM db1.users) UPDATE u SET u.v = 1 FROM c u WHERE u.x = 1"
            self.assertEqual(extract_main_table(q, dialect="tsql"), "db1.users")

        with self.subTest(label="tsql_delete_cte_alias"):
            q = "WITH c AS (SELECT * FROM db1.users) DELETE u FROM c u WHERE u.x = 1"
            self.assertEqual(extract_main_table(q, dialect="tsql"), "db1.users")

        with self.subTest(label="mysql_delete_using_cte_alias"):
            q = "WITH c AS (SELECT * FROM db1.users) DELETE FROM u USING c u WHERE u.x = 1"
            self.assertEqual(extract_main_table(q, dialect="mysql"), "db1.users")


if __name__ == "__main__":
    unittest.main()
