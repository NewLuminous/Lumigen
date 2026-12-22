import unittest
from unittest.mock import MagicMock

from sqlglot import exp, parse_one

from core.config.connection import (
    MSSQLConnectionConfig,
    MySQLConnectionConfig,
    OracleConnectionConfig,
    PostgresConnectionConfig,
)
from engines.spark.errors import NotSupportedError, ProgrammingError, SparkDbApiError
from engines.spark.spark_jdbc import SparkJDBCCursor


class TestSparkJDBCCursor(unittest.TestCase):
    def test_oracle_sid_uses_colon_separator_and_missing_service_and_sid_raises(self):
        with self.subTest(case="sid_uses_colon"):
            cfg = OracleConnectionConfig(
                host="ora-host",
                port=1521,
                user="u",
                password="p",
                sid="ORCL",
                check_import=False,
            )
            opts = SparkJDBCCursor._jdbc_options_factory(cfg)
            self.assertEqual(opts["url"], "jdbc:oracle:thin:@ora-host:1521:ORCL")

        with self.subTest(case="missing_both_service_name_and_sid"):
            cfg = OracleConnectionConfig(
                host="ora-host",
                port=1521,
                user="u",
                password="p",
                check_import=False,
            )
            with self.assertRaises((ValueError, SparkDbApiError)):
                SparkJDBCCursor._jdbc_options_factory(cfg)

    def test_mysql_url_includes_database_and_handles_none_port(self):
        with self.subTest(case="with_port_and_database"):
            cfg = MySQLConnectionConfig(
                host="mysql-host",
                port=3306,
                user="u",
                password="p",
                database="analytics",
                check_import=False,
            )
            opts = SparkJDBCCursor._jdbc_options_factory(cfg)
            self.assertEqual(opts["url"], "jdbc:mysql://mysql-host:3306/analytics")

        with self.subTest(case="none_port_with_database"):
            cfg = MySQLConnectionConfig(
                host="mysql-host",
                port=None,
                user="u",
                password="p",
                database="analytics",
                check_import=False,
            )
            opts = SparkJDBCCursor._jdbc_options_factory(cfg)
            self.assertNotIn(":None", opts["url"])
            self.assertIn(
                opts["url"],
                {"jdbc:mysql://mysql-host/analytics", "jdbc:mysql://mysql-host:3306/analytics"},
            )

        with self.subTest(case="none_port_and_none_database"):
            cfg = MySQLConnectionConfig(
                host="mysql-host",
                port=None,
                user="u",
                password="p",
                database=None,
                check_import=False,
            )
            opts = SparkJDBCCursor._jdbc_options_factory(cfg)
            self.assertNotIn(":None", opts["url"])
            self.assertNotIn("/None", opts["url"])
            self.assertIn(
                opts["url"],
                {"jdbc:mysql://mysql-host", "jdbc:mysql://mysql-host:3306"},
            )

    def test_mssql_url_handles_none_port_empty_or_none_database_and_tls_flags(self):
        with self.subTest(case="none_port"):
            cfg = MSSQLConnectionConfig(
                host="sql-host",
                port=None,
                user="sa",
                password="p",
                database="app",
                check_import=False,
            )
            opts = SparkJDBCCursor._jdbc_options_factory(cfg)
            self.assertNotIn(":None", opts["url"])

        for db_val in (None, ""):
            with self.subTest(case="empty_or_none_database", database=db_val):
                cfg = MSSQLConnectionConfig(
                    host="sql-host",
                    port=1433,
                    user="sa",
                    password="p",
                    database=db_val,
                    check_import=False,
                )
                opts = SparkJDBCCursor._jdbc_options_factory(cfg)
                self.assertNotIn("databaseName=None", opts["url"])
                self.assertNotIn("databaseName=;", opts["url"])
                self.assertFalse(opts["url"].endswith("databaseName="))

        with self.subTest(case="explicit_false_tls_flags"):
            cfg = MSSQLConnectionConfig(
                host="sql-host",
                port=1433,
                user="sa",
                password="p",
                database="app",
                encrypt=False,
                trust_server_certificate=False,
                check_import=False,
            )
            opts = SparkJDBCCursor._jdbc_options_factory(cfg)
            self.assertIn("encrypt=false", opts["url"].lower())
            self.assertIn("trustservercertificate=false", opts["url"].lower())

    def test_execute_read_does_not_fail_on_valid_native_sql_unparseable_by_sqlglot(self):
        cfg = OracleConnectionConfig(
            host="ora-host",
            port=1521,
            user="u",
            password="p",
            service_name="PROD",
            check_import=False,
        )
        spark = MagicMock()
        expected_df = MagicMock()
        spark.read.format.return_value.options.return_value.option.return_value.load.return_value = expected_df

        cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)
        native_query = (
            "SELECT * FROM sales "
            "MODEL DIMENSION BY (country) MEASURES (amount) RULES (amount[ANY] = amount[CV()] * 2)"
        )

        cursor.execute(native_query)

        spark.read.format.return_value.options.return_value.option.assert_called_with("query", native_query)
        self.assertIs(cursor.fetchdf(), expected_df)

    def test_write_handles_insert_expression_without_overwrite_arg(self):
        cfg = OracleConnectionConfig(
            host="ora-host",
            port=1521,
            user="u",
            password="p",
            service_name="PROD",
            check_import=False,
        )
        spark = MagicMock()
        cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)

        df = MagicMock()
        writer = df.write.format.return_value.options.return_value.option.return_value
        writer.mode.return_value = writer

        insert_exp = exp.Insert(this=exp.to_table("users"))
        cursor._write(insert_exp, df)

        writer.mode.assert_called_once_with("append")
        writer.save.assert_called_once()

    def test_execute_rejects_parameters_with_not_supported_error(self):
        cfg = OracleConnectionConfig(
            host="ora-host",
            port=1521,
            user="u",
            password="p",
            service_name="PROD",
            check_import=False,
        )
        spark = MagicMock()
        cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)

        with self.assertRaises(NotSupportedError):
            cursor.execute("SELECT * FROM users WHERE id = ?", parameters=[1])

        spark.read.format.assert_not_called()

    def test_execute_with_dataframe_and_non_insert_query_raises_error(self):
        cfg = OracleConnectionConfig(
            host="ora-host",
            port=1521,
            user="u",
            password="p",
            service_name="PROD",
            check_import=False,
        )
        spark = MagicMock()
        cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)

        batch_df = MagicMock()
        batch_df.isStreaming = False

        with self.assertRaises((SparkDbApiError, ValueError)):
            cursor.execute("SELECT * FROM users", df=batch_df)

        spark.read.format.assert_not_called()

    def test_jdbc_options_omits_none_user_and_password(self):
        cfg = MSSQLConnectionConfig(
            host="sql-host",
            port=1433,
            database="app",
            user=None,
            password=None,
            check_import=False,
        )
        opts = SparkJDBCCursor._jdbc_options_factory(cfg)

        self.assertNotIn("user", opts)
        self.assertNotIn("password", opts)
        self.assertTrue(all(v is not None for v in opts.values()))

    def test_execute_with_streaming_dataframe_and_non_insert_query_fails_fast(self):
        cfg = OracleConnectionConfig(
            host="ora-host",
            port=1521,
            user="u",
            password="p",
            service_name="PROD",
            check_import=False,
        )
        spark = MagicMock()
        spark.conf.get.return_value = "file:///tmp/ckpt"
        cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)

        streaming_df = MagicMock()
        streaming_df.isStreaming = True
        writer = streaming_df.writeStream
        writer.option.return_value = writer
        writer.outputMode.return_value = writer
        writer.trigger.return_value = writer
        writer.foreachBatch.return_value = writer
        query = MagicMock()
        query.name = "bad_stream_query"
        query.isActive = True
        writer.start.return_value = query

        with self.assertRaises((SparkDbApiError, ValueError)):
            cursor.execute("SELECT * FROM users", df=streaming_df)

        streaming_df.writeStream.option.assert_not_called()

    def test_write_overwrite_with_truncate_none_defaults_to_true(self):
        cfg = OracleConnectionConfig(
            host="ora-host",
            port=1521,
            user="u",
            password="p",
            service_name="PROD",
            check_import=False,
        )
        spark = MagicMock()
        cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)

        captured_options = {}
        df = MagicMock()
        writer = MagicMock()
        writer.options.return_value = writer
        writer.mode.return_value = writer

        def _option(key, value):
            captured_options[key] = value
            return writer

        writer.option.side_effect = _option
        df.write.format.return_value = writer

        insert_exp = exp.Insert(this=exp.to_table("users"), overwrite=True)
        cursor._write(insert_exp, df, truncate=None)

        self.assertIs(captured_options.get("truncate"), True)

    def test_execute_clears_previous_read_state_on_failed_read_and_on_write(self):
        cfg = OracleConnectionConfig(
            host="ora-host",
            port=1521,
            user="u",
            password="p",
            service_name="PROD",
            check_import=False,
        )

        with self.subTest(case="failed_read"):
            spark = MagicMock()
            df1 = MagicMock(name="df1")
            df1.collect.return_value = [(1,)]
            spark.read.format.return_value.options.return_value.option.return_value.load.side_effect = [
                df1,
                RuntimeError("jdbc error"),
            ]
            cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)
            cursor.execute("SELECT 1")
            self.assertEqual(cursor.fetchone(), (1,))

            with self.assertRaises(RuntimeError):
                cursor.execute("SELECT 2")

            self.assertIsNone(cursor.fetchdf())
            with self.assertRaises(ProgrammingError):
                cursor.fetchall()

        with self.subTest(case="write_after_read"):
            spark = MagicMock()
            df1 = MagicMock(name="df1")
            df1.collect.return_value = [(1,)]
            spark.read.format.return_value.options.return_value.option.return_value.load.return_value = df1
            cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)
            cursor.execute("SELECT 1")
            self.assertEqual(cursor.fetchone(), (1,))

            batch_df = MagicMock()
            batch_df.isStreaming = False
            cursor.execute("INSERT INTO users SELECT * FROM DUAL", df=batch_df)

            self.assertIsNone(cursor.fetchdf())
            with self.assertRaises(ProgrammingError):
                cursor.fetchall()

    def test_execute_read_strips_trailing_semicolon_for_spark_jdbc_subquery(self):
        cfg = OracleConnectionConfig(
            host="ora-host",
            port=1521,
            user="u",
            password="p",
            service_name="PROD",
            check_import=False,
        )
        spark = MagicMock()
        captured_options = {}

        def _option(key, value):
            captured_options[key] = value
            return loader

        loader = MagicMock()
        loader.option.side_effect = _option
        spark.read.format.return_value.options.return_value = loader

        cursor = SparkJDBCCursor(spark, dialect="oracle", connection_config=cfg)
        cursor.execute("SELECT * FROM users;  ")

        passed_query = captured_options.get("query")
        self.assertEqual(passed_query, "SELECT * FROM users")
        self.assertFalse(passed_query.rstrip().endswith(";"))

    def test_jdbc_options_preserves_postgres_sslmode_and_mysql_ssl_disabled(self):
        with self.subTest(case="postgres_sslmode"):
            cfg = PostgresConnectionConfig(
                host="pg-host",
                port=5432,
                user="u",
                password="p",
                database="app",
                sslmode="verify-full",
                check_import=False,
            )
            opts = SparkJDBCCursor._jdbc_options_factory(cfg)
            self.assertTrue(
                "sslmode=verify-full" in opts["url"] or opts.get("sslmode") == "verify-full",
                msg=f"Postgres sslmode dropped: {opts}",
            )

        with self.subTest(case="mysql_ssl_disabled"):
            cfg = MySQLConnectionConfig(
                host="mysql-host",
                port=3306,
                user="u",
                password="p",
                database="app",
                ssl_disabled=True,
                check_import=False,
            )
            opts = SparkJDBCCursor._jdbc_options_factory(cfg)
            self.assertTrue(
                "sslmode=disabled" in opts["url"].lower()
                or "usessl=false" in opts["url"].lower()
                or str(opts.get("sslMode", "")).lower() == "disabled"
                or str(opts.get("useSSL", "")).lower() == "false",
                msg=f"MySQL ssl_disabled dropped: {opts}",
            )

    def test_execute_insert_missing_target_table_does_not_overwrite_select_source_table(self):
        cfg = PostgresConnectionConfig(
            host="pg-host",
            port=5432,
            user="u",
            password="p",
            database="app",
            check_import=False,
        )
        spark = MagicMock()
        cursor = SparkJDBCCursor(spark, dialect="postgres", connection_config=cfg)

        batch_df = MagicMock()
        batch_df.isStreaming = False

        with self.assertRaises((ProgrammingError, ValueError)):
            cursor.execute("INSERT OVERWRITE TABLE SELECT * FROM important_source", df=batch_df)

        batch_df.write.format.assert_not_called()

    def test_execute_streaming_insert_missing_target_table_fails_fast(self):
        cfg = PostgresConnectionConfig(
            host="pg-host",
            port=5432,
            user="u",
            password="p",
            database="app",
            check_import=False,
        )
        spark = MagicMock()
        spark.conf.get.return_value = "file:///tmp/ckpt"
        cursor = SparkJDBCCursor(spark, dialect="postgres", connection_config=cfg)

        streaming_df = MagicMock()
        streaming_df.isStreaming = True
        writer = streaming_df.writeStream
        writer.option.return_value = writer
        writer.outputMode.return_value = writer
        writer.trigger.return_value = writer
        writer.foreachBatch.return_value = writer
        query = MagicMock()
        query.name = "bad_stream_query"
        query.isActive = True
        writer.start.return_value = query

        with self.assertRaises((ProgrammingError, ValueError)):
            cursor.execute("INSERT INTO VALUES (1)", df=streaming_df)

        streaming_df.writeStream.option.assert_not_called()

    def test_write_strips_table_alias_from_dbtable_option(self):
        cfg = PostgresConnectionConfig(
            host="pg-host",
            port=5432,
            user="u",
            password="p",
            database="app",
            check_import=False,
        )
        spark = MagicMock()
        cursor = SparkJDBCCursor(spark, dialect="postgres", connection_config=cfg)

        captured_options = {}
        batch_df = MagicMock()
        batch_df.isStreaming = False
        writer = MagicMock()
        writer.options.return_value = writer
        writer.mode.return_value = writer

        def _option(key, value):
            captured_options[key] = value
            return writer

        writer.option.side_effect = _option
        batch_df.write.format.return_value = writer

        cursor.execute("INSERT INTO public.users AS u SELECT 1", df=batch_df)

        self.assertEqual(captured_options.get("dbtable"), "public.users")

    def test_execute_read_preserves_valid_subquery_wrapping_with_trailing_line_comment(self):
        cfg = PostgresConnectionConfig(
            host="pg-host",
            port=5432,
            user="u",
            password="p",
            database="app",
            check_import=False,
        )
        cases = (
            ("trailing_comment", "SELECT * FROM users\nWHERE active = 1 -- only active rows\n", False),
            ("semicolon_before_comment", "SELECT * FROM users; -- end of query\n", True),
        )
        for case_name, sql, check_no_semicolon in cases:
            with self.subTest(case=case_name):
                spark = MagicMock()
                captured_options = {}
                loader = MagicMock()

                def _option(key, value):
                    captured_options[key] = value
                    return loader

                loader.option.side_effect = _option
                spark.read.format.return_value.options.return_value = loader

                cursor = SparkJDBCCursor(spark, dialect="postgres", connection_config=cfg)
                cursor.execute(sql)

                passed_query = captured_options.get("query")
                if check_no_semicolon:
                    self.assertNotIn(";", passed_query)
                wrapped = f"SELECT * FROM ({passed_query}) SPARK_GEN_SUBQ_0 WHERE 1=0"
                parsed = parse_one(wrapped, dialect="postgres")
                self.assertIsInstance(parsed, exp.Select)


if __name__ == "__main__":
    unittest.main()
