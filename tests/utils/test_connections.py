import unittest
from utils.connections import JdbcUriTranslator, HadoopS3PropertiesSyncer


class TestJdbcUriTranslator(unittest.TestCase):
    def test_oracle_thin_username_only_roundtrip(self):
        jdbc = JdbcUriTranslator.translate_to_jdbc("oracle+oracledb://admin@localhost:1521/ORCL")
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy(jdbc),
            "oracle+oracledb://admin@localhost:1521/ORCL",
        )

    def test_oracle_thin_special_char_password_no_double_encoding(self):
        jdbc = JdbcUriTranslator.translate_to_jdbc(
            "oracle+oracledb://localhost:1521/ORCL",
            user="admin",
            password="p@ss",
        )
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy(jdbc),
            "oracle+oracledb://admin:p%40ss@localhost:1521/ORCL",
        )

    def test_oracle_thin_slash_in_password(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy("jdbc:oracle:thin:admin/pa/ss@localhost:1521:ORCL"),
            "oracle+oracledb://admin:pa%2Fss@localhost:1521/ORCL",
        )

    def test_ipv6_host_preserves_brackets(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy("jdbc:postgresql://[::1]:5432/mydb"),
            "postgresql+psycopg2://[::1]:5432/mydb",
        )
        self.assertEqual(
            JdbcUriTranslator.translate_to_jdbc("postgresql+psycopg2://[::1]:5432/mydb"),
            "jdbc:postgresql://[::1]:5432/mydb",
        )

    def test_driver_qualified_sqlite_and_empty_host_preserve_slashes(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy("sqlite+pysqlite:///test.db"),
            "sqlite+pysqlite:///test.db",
        )
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy("jdbc:postgresql:///mydb"),
            "postgresql+psycopg2:///mydb",
        )

    def test_sqlserver_database_name_in_path(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy(
                "jdbc:sqlserver://localhost:1433;databaseName=mydb;user=sa;password=secret"
            ),
            "mssql+pyodbc://sa:secret@localhost:1433/mydb",
        )

    def test_sqlserver_password_with_plus_and_ampersand_roundtrip(self):
        for uri in (
            "mssql+pyodbc://sa:a%2Bb@localhost:1433/mydb",
            "mssql+pyodbc://sa:a%26b@localhost:1433/mydb",
        ):
            with self.subTest(uri=uri):
                jdbc = JdbcUriTranslator.translate_to_jdbc(uri)
                self.assertEqual(JdbcUriTranslator.translate_to_sqlalchemy(jdbc), uri)

    def test_oracle_thin_service_name_without_port_roundtrip(self):
        uri = "oracle+oracledb://admin:secret@localhost/?service_name=ORCL"
        jdbc = JdbcUriTranslator.translate_to_jdbc(uri)
        self.assertEqual(JdbcUriTranslator.translate_to_sqlalchemy(jdbc), uri)

    def test_oracle_thin_port_without_sid_or_service_roundtrip(self):
        uri = "oracle+oracledb://admin:secret@localhost:1521"
        jdbc = JdbcUriTranslator.translate_to_jdbc(uri)
        self.assertEqual(JdbcUriTranslator.translate_to_sqlalchemy(jdbc), uri)

    def test_sqlserver_password_with_semicolon_roundtrip(self):
        uri = "mssql+pyodbc://sa:p%3Bw@localhost:1433/mydb"
        jdbc = JdbcUriTranslator.translate_to_jdbc(uri)
        self.assertEqual(JdbcUriTranslator.translate_to_sqlalchemy(jdbc), uri)

    def test_repeated_query_params_are_preserved(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy(
                "jdbc:postgresql://localhost:5432/mydb?options=a&options=b"
            ),
            "postgresql+psycopg2://localhost:5432/mydb?options=a&options=b",
        )
        self.assertEqual(
            JdbcUriTranslator.translate_to_jdbc(
                "postgresql+psycopg2://localhost:5432/mydb?options=a&options=b"
            ),
            "jdbc:postgresql://localhost:5432/mydb?options=a&options=b",
        )

    def test_sqlite_translate_to_jdbc_preserves_query_params(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_jdbc("sqlite:///:memory:?cache=shared"),
            "jdbc:sqlite::memory:?cache=shared",
        )

    def test_oracle_thin_port_with_trailing_slash_does_not_corrupt_port_into_path(self):
        with self.subTest("anonymous"):
            self.assertEqual(
                JdbcUriTranslator.translate_to_sqlalchemy("jdbc:oracle:thin:@//localhost:1521/"),
                "oracle+oracledb://localhost:1521/",
            )
        with self.subTest("with_creds"):
            self.assertEqual(
                JdbcUriTranslator.translate_to_sqlalchemy("jdbc:oracle:thin:admin/secret@//localhost:1521/"),
                "oracle+oracledb://admin:secret@localhost:1521/",
            )

    def test_sqlserver_case_insensitive_credential_properties_are_extracted_and_not_leaked(self):
        uri = "jdbc:sqlserver://localhost:1433;databaseName=mydb;User=sa;Password=secret"
        with self.subTest("translate_to_sqlalchemy"):
            self.assertEqual(
                JdbcUriTranslator.translate_to_sqlalchemy(uri),
                "mssql+pyodbc://sa:secret@localhost:1433/mydb",
            )
        with self.subTest("translate_to_sqlalchemy_override"):
            self.assertEqual(
                JdbcUriTranslator.translate_to_sqlalchemy(uri, user="admin", password="new"),
                "mssql+pyodbc://admin:new@localhost:1433/mydb",
            )
        with self.subTest("translate_to_jdbc_override"):
            self.assertEqual(
                JdbcUriTranslator.translate_to_jdbc(uri, password="new"),
                "jdbc:sqlserver://localhost:1433;user=sa;password=new;databaseName=mydb",
            )

    def test_blank_query_params_are_preserved(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy(
                "jdbc:postgresql://localhost:5432/mydb?ssl=&foo=bar"
            ),
            "postgresql+psycopg2://localhost:5432/mydb?ssl=&foo=bar",
        )
        self.assertEqual(
            JdbcUriTranslator.translate_to_jdbc(
                "postgresql+psycopg2://localhost:5432/mydb?ssl=&foo=bar"
            ),
            "jdbc:postgresql://localhost:5432/mydb?ssl=&foo=bar",
        )

    def test_sqlserver_scheme_without_jdbc_prefix_translate_to_jdbc(self):
        jdbc = JdbcUriTranslator.translate_to_jdbc(
            "sqlserver://localhost:1433;databaseName=mydb;user=sa;password=secret"
        )
        self.assertNotIn("?", jdbc)
        self.assertIn(";", jdbc)
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy(jdbc),
            "mssql+pyodbc://sa:secret@localhost:1433/mydb",
        )

    def test_oracle_thin_empty_password_with_slash(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy("jdbc:oracle:thin:admin/@localhost:1521:ORCL"),
            "oracle+oracledb://admin@localhost:1521/ORCL",
        )

    def test_sqlite_translate_to_sqlalchemy_ignores_credentials(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy("sqlite:///test.db", user="u", password="p"),
            "sqlite:///test.db",
        )

    def test_driver_qualified_sqlite_translate_to_sqlalchemy_ignores_credentials(self):
        self.assertEqual(
            JdbcUriTranslator.translate_to_sqlalchemy("sqlite+pysqlite:///test.db", user="u", password="p"),
            "sqlite+pysqlite:///test.db",
        )


class TestHadoopS3PropertiesSyncer(unittest.TestCase):
    def test_proxy_ipv6_host_preserves_brackets(self):
        hadoop = {"fs.s3a.proxy.host": "::1", "fs.s3a.proxy.port": "8080"}
        s3 = {}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(s3["s3.proxy-uri"], "http://[::1]:8080")

    def test_anonymous_sync_is_idempotent(self):
        hadoop = {}
        s3 = {"s3.anonymous": "true"}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        first_snapshot = (dict(hadoop), dict(s3))

        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        second_snapshot = (dict(hadoop), dict(s3))
        self.assertEqual(first_snapshot, second_snapshot)

    def test_hadoop_anonymous_sync_is_idempotent(self):
        hadoop = {
            "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider"
        }
        s3 = {}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        first_snapshot = (dict(hadoop), dict(s3))

        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        second_snapshot = (dict(hadoop), dict(s3))
        self.assertEqual(first_snapshot, second_snapshot)
        self.assertNotIn("fs.s3a.access.key", hadoop)

    def test_none_s3_properties_do_not_corrupt_hadoop(self):
        with self.subTest("client.region"):
            hadoop, s3 = {}, {"client.region": None}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertNotIn("fs.s3a.endpoint.region", hadoop)

        with self.subTest("s3.sse.key"):
            hadoop, s3 = {}, {"s3.sse.key": None}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertNotIn("fs.s3a.server-side-encryption.key", hadoop)

        with self.subTest("s3.access-key-id"):
            hadoop, s3 = {}, {"s3.access-key-id": None}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertNotIn("fs.s3a.aws.credentials.provider", hadoop)

    def test_explicit_s3_anonymous_false_does_not_enable_hadoop_anonymous(self):
        hadoop, s3 = {}, {"s3.anonymous": "false", "s3.access-key-id": ""}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertNotIn("fs.s3a.aws.credentials.provider", hadoop)

    def test_none_s3_proxy_uri_allows_hadoop_proxy_sync(self):
        hadoop = {"fs.s3a.proxy.host": "proxy.local", "fs.s3a.proxy.port": "8080"}
        s3 = {"s3.proxy-uri": None}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(s3["s3.proxy-uri"], "http://proxy.local:8080")

    def test_none_boolean_properties_are_not_coerced_to_false(self):
        with self.subTest("s3.path-style-access"):
            hadoop, s3 = {}, {"s3.path-style-access": None}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertIsNone(s3["s3.path-style-access"])
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertNotIn("fs.s3a.path.style.access", hadoop)

        with self.subTest("fs.s3a.path.style.access"):
            hadoop, s3 = {"fs.s3a.path.style.access": None}, {}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertIsNone(hadoop["fs.s3a.path.style.access"])

        with self.subTest("fs.s3a.connection.ssl.enabled"):
            hadoop, s3 = {"fs.s3a.connection.ssl.enabled": None}, {}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertIsNone(hadoop["fs.s3a.connection.ssl.enabled"])

    def test_boolean_normalization_strips_whitespace(self):
        hadoop = {
            "fs.s3a.path.style.access": " true ",
            "fs.s3a.connection.ssl.enabled": " true ",
        }
        s3 = {}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(hadoop["fs.s3a.path.style.access"], "true")
        self.assertEqual(s3["s3.path-style-access"], "true")
        self.assertEqual(hadoop["fs.s3a.connection.ssl.enabled"], "true")

    def test_hadoop_anonymous_populates_none_s3_keys(self):
        hadoop = {
            "fs.s3a.aws.credentials.provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider"
        }
        s3 = {
            "s3.anonymous": None,
            "s3.access-key-id": None,
            "s3.secret-access-key": None,
        }
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(s3["s3.anonymous"], "true")
        self.assertEqual(s3["s3.access-key-id"], "")
        self.assertEqual(s3["s3.secret-access-key"], "")

    def test_empty_s3_credentials_anonymous_sync_is_idempotent_and_does_not_leak_empty_keys(self):
        hadoop = {}
        s3 = {"s3.access-key-id": "", "s3.secret-access-key": ""}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        first_snapshot = (dict(hadoop), dict(s3))

        self.assertNotIn("fs.s3a.access.key", hadoop)
        self.assertNotIn("fs.s3a.secret.key", hadoop)

        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        second_snapshot = (dict(hadoop), dict(s3))
        self.assertEqual(first_snapshot, second_snapshot)

    def test_ssl_enabled_normalization_matches_endpoint_scheme(self):
        hadoop = {"fs.s3a.endpoint": "minio:9000", "fs.s3a.connection.ssl.enabled": "0"}
        s3 = {}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(hadoop["fs.s3a.connection.ssl.enabled"], "false")
        self.assertEqual(s3["s3.endpoint"], "http://minio:9000")

    def test_s3_sse_c_with_whitespace_maps_to_hadoop_custom_key(self):
        hadoop = {}
        s3 = {"s3.sse.type": " SSE-C ", "s3.sse.key": "k1"}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(hadoop.get("fs.s3a.server-side-encryption.custom.key"), "k1")
        self.assertNotIn("fs.s3a.server-side-encryption.key", hadoop)

    def test_hadoop_sse_custom_key_without_algorithm_does_not_pollute_hadoop_key(self):
        hadoop = {"fs.s3a.server-side-encryption.custom.key": "k1"}
        s3 = {}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(s3["s3.sse.key"], "k1")
        self.assertNotIn("fs.s3a.server-side-encryption.key", hadoop)

    def test_hadoop_to_s3_sse_key_respects_sse_algorithm(self):
        hadoop = {
            "fs.s3a.server-side-encryption-algorithm": "SSE-C",
            "fs.s3a.server-side-encryption.key": "kms-key",
            "fs.s3a.server-side-encryption.custom.key": "custom-key",
        }
        s3 = {}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(s3["s3.sse.key"], "custom-key")

    def test_s3_region_and_thread_alias_sync_is_idempotent(self):
        with self.subTest("client.region"):
            hadoop, s3 = {}, {"client.region": "us-east-1"}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            first_snapshot = (dict(hadoop), dict(s3))
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertEqual((dict(hadoop), dict(s3)), first_snapshot)

        with self.subTest("s3.delete.num-threads"):
            hadoop, s3 = {}, {"s3.delete.num-threads": "8"}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            first_snapshot = (dict(hadoop), dict(s3))
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertEqual((dict(hadoop), dict(s3)), first_snapshot)

    def test_s3_anonymous_does_not_override_real_hadoop_credentials(self):
        with self.subTest("s3_anonymous_true"):
            hadoop = {"fs.s3a.access.key": "AKIA", "fs.s3a.secret.key": "SECRET"}
            s3 = {"s3.anonymous": "true"}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertNotIn("fs.s3a.aws.credentials.provider", hadoop)

        with self.subTest("s3_empty_credentials"):
            hadoop = {"fs.s3a.access.key": "AKIA", "fs.s3a.secret.key": "SECRET"}
            s3 = {"s3.access-key-id": "", "s3.secret-access-key": ""}
            HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
            self.assertNotIn("fs.s3a.aws.credentials.provider", hadoop)

    def test_hadoop_to_s3_sse_key_respects_s3_sse_type(self):
        hadoop = {
            "fs.s3a.server-side-encryption.key": "kms-key",
            "fs.s3a.server-side-encryption.custom.key": "custom-key",
        }
        s3 = {"s3.sse.type": "SSE-C"}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(s3["s3.sse.key"], "custom-key")

    def test_s3_proxy_uri_does_not_overwrite_existing_hadoop_proxy_subproperties(self):
        hadoop = {"fs.s3a.proxy.port": "9999", "fs.s3a.proxy.username": "keepme"}
        s3 = {"s3.proxy-uri": "http://other:pw@proxy.local:8080"}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(hadoop["fs.s3a.proxy.host"], "proxy.local")
        self.assertEqual(hadoop["fs.s3a.proxy.port"], "9999")
        self.assertEqual(hadoop["fs.s3a.proxy.username"], "keepme")

    def test_hadoop_size_with_byte_suffixes_parses_to_bytes(self):
        hadoop = {"fs.s3a.multipart.size": "64MB", "fs.s3a.multipart.threshold": "128KB"}
        s3 = {}
        HadoopS3PropertiesSyncer.sync_inplace(hadoop, s3)
        self.assertEqual(s3["s3.multipart.part-size-bytes"], str(64 * 1024**2))
        self.assertEqual(s3["s3.multipart.threshold"], str(128 * 1024))


if __name__ == "__main__":
    unittest.main()
