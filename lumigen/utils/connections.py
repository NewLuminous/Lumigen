from __future__ import annotations
import typing as t
import re
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode, quote, unquote, urlparse


def _format_host(hostname: str) -> str:
    """Wraps bare IPv6 literal hosts in square brackets for URI netloc/authority formatting."""
    if hostname and ":" in hostname and not (hostname.startswith("[") and hostname.endswith("]")):
        return f"[{hostname}]"
    return hostname


class JdbcUriTranslator:
    """
    Utility class dedicated to translating connection URIs between Java JDBC and Python SQLAlchemy.
    """
    
    DIALECT_MAP = {
        "mysql": "mysql+pymysql",
        "postgresql": "postgresql+psycopg2",
        "postgres": "postgresql+psycopg2",
        "db2": "db2+ibm_db",
        "kingbase": "kingbase+ksycopg2",
        "kingbase8": "kingbase+ksycopg2",
        "oceanbase": "oceanbase+pymysql",
        "redshift": "redshift+psycopg2",
        "mssql": "mssql+pyodbc",
        "sqlserver": "mssql+pyodbc",
        "oracle": "oracle+oracledb",
        "snowflake": "snowflake",
        "hivejdbc": "hive",
        "hive2": "hive",
        "phoenix": "phoenix",
        "vertica": "vertica+vertica_python",
    }

    REVERSE_DIALECT_MAP = {
        "mssql": "sqlserver",
        "postgres": "postgresql",
    }

    @staticmethod
    def _pop_query_param(
        q_pairs: t.List[t.Tuple[str, str]],
        *names: str,
        case_insensitive: bool = False,
    ) -> t.Optional[str]:
        target_set = {name.lower() for name in names} if case_insensitive else set(names)
        result: t.Optional[str] = None
        remaining: t.List[t.Tuple[str, str]] = []
        for k, v in q_pairs:
            cmp_k = k.lower() if case_insensitive else k
            if cmp_k in target_set:
                result = v
            else:
                remaining.append((k, v))
        q_pairs[:] = remaining
        return result

    @classmethod
    def _normalize_uri_for_parsing(cls, uri: str) -> t.Tuple[str, bool]:
        """Strips JDBC prefixes and normalizes edge cases so urlsplit works reliably."""
        is_jdbc = uri.startswith("jdbc:")
        uri_core = uri[len("jdbc:"):] if is_jdbc else uri

        # Oracle Thin: host[:port]:SID or //host[:port]/SERVICE, with or without user[/password]@.
        # SQLAlchemy reads the URL database as the SID, a service goes in ?service_name=.
        match_oracle = re.match(
            r"^oracle:thin:(?:([^/@]+)(?:/([^@]*))?)?@(?://)?(\[[^\]]+\]|[^/:?]+)(?::(\d+))?(?:([:/])([^?]*))?(?:\?(.*))?$",
            uri_core,
        )
        if match_oracle:
            u, p, host, port, separator, db, query = match_oracle.groups()
            if u and p:
                auth = f"{quote(unquote(u), safe='')}:{quote(unquote(p), safe='')}@"
            elif u:
                auth = f"{quote(unquote(u), safe='')}@"
            else:
                auth = ""
            if separator == "/":
                params = [f"service_name={quote(unquote(db), safe='')}"] if db else []
                target = "/"
            elif separator == ":" and db:
                params = []
                target = f"/{db}"
            else:
                params = []
                target = ""
            params += [query] if query else []
            port_str = f":{port}" if port else ""
            uri_core = f"oracle://{auth}{_format_host(host)}{port_str}{target}" + (f"?{'&'.join(params)}" if params else "")

        # SQL Server format: sqlserver://host;db=x;user=y
        if uri_core.startswith("sqlserver://") or uri_core.startswith("mssql+pyodbc://"):
            parts = uri_core.split(";", 1)
            if len(parts) == 2 and "?" not in parts[0]:
                pairs = [
                    (k, v_braced.replace("}}", "}") if v_braced else (v_plain or ""))
                    for k, v_braced, v_plain in re.findall(
                        r"([^;=]+)(?:=(?:\{((?:}}|[^}])*)\}|([^;]*)))?(?:;|$)",
                        parts[1],
                    )
                ]
                uri_core = f"{parts[0]}?{urlencode(pairs)}"

        return uri_core, is_jdbc

    @classmethod
    def translate_to_sqlalchemy(cls, uri: str, user: str = "", password: str = "") -> str:
        """Translates a Java JDBC URI into a Python SQLAlchemy URI."""
        uri_core, is_jdbc = cls._normalize_uri_for_parsing(uri)
        parsed = urlsplit(uri_core)

        # Extract and resolve credentials
        q_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        q_user_val = cls._pop_query_param(q_pairs, "user", case_insensitive=True)
        q_username_val = cls._pop_query_param(q_pairs, "username", case_insensitive=True)
        q_user = q_user_val or q_username_val
        q_pass = cls._pop_query_param(q_pairs, "password", case_insensitive=True)
        netloc_user = unquote(parsed.username) if parsed.username else None
        netloc_pass = unquote(parsed.password) if parsed.password else None

        # Resolve final credentials (Priority: 1. Kwargs, 2. Netloc, 3. Query string)
        final_user = user or netloc_user or q_user or ""
        final_pass = password or netloc_pass or q_pass or ""

        # Percent-encode for safe embedding (e.g. P@$$w0rd -> P%40%24%24w0rd)
        enc_user = quote(final_user, safe="") if final_user else ""
        enc_pass = quote(final_pass, safe="") if final_pass else ""
        auth_str = f"{enc_user}:{enc_pass}@" if enc_user and enc_pass else (f"{enc_user}@" if enc_user else "")

        # Reconstruct Netloc
        hostname = _format_host(parsed.hostname or "")
        port_str = f":{parsed.port}" if parsed.port else ""
        new_netloc = f"{auth_str}{hostname}{port_str}"

        scheme = parsed.scheme.lower()
        path = parsed.path

        # Specialized SQLite translation rules
        if scheme.split("+")[0] == "sqlite":
            if is_jdbc:
                remainder = uri[len("jdbc:sqlite:"):]
                if remainder == ":memory:":
                    return "sqlite:///:memory:"
                elif remainder.startswith("///"):
                    # Absolute path with 3 slashes -> SQLAlchemy needs 4 slashes
                    return f"sqlite:////{remainder[3:]}"
                elif remainder.startswith("//"):
                    return f"sqlite:///{remainder[2:]}"
                elif remainder.startswith("/"):
                    # Absolute path with 1 slash -> SQLAlchemy needs 4 slashes
                    return f"sqlite:////{remainder[1:]}"
                else:
                    # Relative path (e.g., test.db) -> SQLAlchemy needs 3 slashes
                    return f"sqlite:///{remainder}"
            else:
                new_query = urlencode(q_pairs)
                suffix = (f"?{new_query}" if new_query else "") + (f"#{parsed.fragment}" if parsed.fragment else "")
                if uri_core.lower().startswith(f"{scheme}://"):
                    return f"{scheme}://{parsed.netloc}{path}{suffix}"
                return f"{scheme}:{path}{suffix}"
        else:
            new_scheme = cls.DIALECT_MAP.get(scheme, scheme) if is_jdbc else scheme

        if scheme in ("sqlserver", "mssql", "mssql+pyodbc") and path in ("", "/"):
            db_name = cls._pop_query_param(q_pairs, "databasename", "database", case_insensitive=True)
            if db_name:
                path = f"/{db_name.lstrip('/')}"

        # Reconstruct and return the final URI
        new_query = urlencode(q_pairs)
        if uri_core.lower().startswith(f"{scheme}://") and not new_netloc:
            suffix = (f"?{new_query}" if new_query else "") + (f"#{parsed.fragment}" if parsed.fragment else "")
            return f"{new_scheme}://{path}{suffix}"
        return urlunsplit((new_scheme, new_netloc, path, new_query, parsed.fragment))
    
    @classmethod
    def translate_to_jdbc(cls, uri: str, user: str = "", password: str = "") -> str:
        """Translates a Python SQLAlchemy URI back into a Java JDBC URI."""
        if "://" not in uri and not uri.startswith("jdbc:sqlite:") and not uri.startswith("sqlite:"):
            # Obscure edge cases that aren't valid URIs at all
            if not uri.startswith("jdbc:oracle:thin:"):
                return uri

        uri_core, is_jdbc = cls._normalize_uri_for_parsing(uri)
        parsed = urlsplit(uri_core)

        # Extract and resolve credentials
        q_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        q_user_val = cls._pop_query_param(q_pairs, "user", case_insensitive=True)
        q_username_val = cls._pop_query_param(q_pairs, "username", case_insensitive=True)
        q_user = q_user_val or q_username_val
        q_pass = cls._pop_query_param(q_pairs, "password", case_insensitive=True)
        
        netloc_user = unquote(parsed.username) if parsed.username else None
        netloc_pass = unquote(parsed.password) if parsed.password else None
        
        # Priority: 1. Kwargs, 2. Netloc, 3. Query string
        final_user = user or netloc_user or q_user or ""
        final_pass = password or netloc_pass or q_pass or ""
        
        # Extract base dialect (e.g., 'mysql+pymysql' -> 'mysql')
        scheme_parts = parsed.scheme.split("+")
        base_dialect = scheme_parts[0].lower()
        
        # Handle SQLite
        if base_dialect == "sqlite":
            if is_jdbc:
                # Credentials usually don't matter for SQLite JDBC, return as-is
                return uri
            else:
                path = parsed.path
                if path == "/:memory:":
                    base = "jdbc:sqlite::memory:"
                elif path.startswith("//"): 
                    # Absolute path: sqlite:////tmp/db.sqlite -> jdbc:sqlite:/tmp/db.sqlite
                    base = f"jdbc:sqlite:{path[1:]}" 
                elif path.startswith("/"): 
                    # Relative path: sqlite:///tmp/db.sqlite -> jdbc:sqlite:tmp/db.sqlite
                    base = f"jdbc:sqlite:{path[1:]}"
                else:
                    base = f"jdbc:sqlite:{path}"
                return f"{base}?{parsed.query}" if parsed.query else base

        # Reconstruct network location without credentials
        hostname = _format_host(parsed.hostname or "")
        port_str = f":{parsed.port}" if parsed.port else ""
        netloc = f"{hostname}{port_str}"
        path = parsed.path

        # Handle Driver-Specific Edge Cases
        if base_dialect in ("mssql", "sqlserver"):
            # SQL Server uses semicolons for attributes instead of standard HTTP query params
            _esc = lambda v: "{" + v.replace("}", "}}") + "}" if (";" in v or v.startswith("{") or "}" in v) else v
            db_name = path.lstrip("/")
            parts = [f"jdbc:sqlserver://{netloc}"]
            if db_name:
                parts.append(f"databaseName={_esc(db_name)}")
            if final_user:
                parts.append(f"user={_esc(final_user)}")
            if final_pass:
                parts.append(f"password={_esc(final_pass)}")
            for k, v in q_pairs:
                parts.append(f"{k}={_esc(v)}")
            return ";".join(parts)
        elif base_dialect == "oracle":
            # Oracle Thin format: the URL database is the SID (host:port:SID), ?service_name= a service (//host:port/SERVICE)
            service_name = cls._pop_query_param(q_pairs, "service_name")
            sid = path.lstrip("/")
            target = f"//{netloc}/{service_name}" if service_name else (f"{netloc}:{sid}" if sid else netloc)
            if final_user and final_pass:
                base_url = f"jdbc:oracle:thin:{quote(final_user, safe='')}/{quote(final_pass, safe='')}@{target}"
            elif final_user:
                base_url = f"jdbc:oracle:thin:{quote(final_user, safe='')}@{target}"
            else:
                base_url = f"jdbc:oracle:thin:@{target}"
            
            # Oracle rarely uses query strings, but append if present
            new_query = urlencode(q_pairs)
            return f"{base_url}?{new_query}" if new_query else base_url
        else:
            # Handle Standard JDBC (MySQL, PostgreSQL, Redshift, Snowflake, etc.)
            jdbc_scheme = base_dialect if is_jdbc else cls.REVERSE_DIALECT_MAP.get(base_dialect, base_dialect)
            
            # JDBC universally accepts credentials as query parameters
            if final_user:
                q_pairs.append(("user", final_user))
            if final_pass:
                q_pairs.append(("password", final_pass))

            new_query = urlencode(q_pairs)
            new_uri = f"jdbc:{jdbc_scheme}://{netloc}{path}"
            
            if new_query:
                new_uri += f"?{new_query}"
                
            return new_uri
    

class HadoopS3PropertiesSyncer:
    """
    Utility class dedicated to bidirectional in-place synchronization of 
    storage configurations between Hadoop (fs.s3a.*) and Python S3 (s3.*).
    """

    # Ref: https://hadoop.apache.org/docs/stable/hadoop-project-dist/hadoop-common/core-default.xml
    # Ref: https://github.com/apache/iceberg/blob/main/aws/src/main/java/org/apache/iceberg/aws/s3/S3FileIOProperties.java
    HADOOP_TO_S3_MAP = {
        "fs.s3a.endpoint": "s3.endpoint",
        "fs.s3a.access.key": "s3.access-key-id",
        "fs.s3a.secret.key": "s3.secret-access-key",
        "fs.s3a.session.token": "s3.session-token",
        "fs.s3a.endpoint.region": "s3.region",
        "fs.s3a.path.style.access": "s3.path-style-access",
        "fs.s3a.etag.checksum.enabled": "s3.checksum-enabled",
        "fs.s3a.server-side-encryption-algorithm": "s3.sse.type",
        "fs.s3a.connection.establish.timeout": "s3.connect-timeout",
        "fs.s3a.connection.timeout": "s3.request-timeout",
        "fs.s3a.attempts.maximum": "s3.connect.max-retries",
        "fs.s3a.multipart.size": "s3.multipart.part-size-bytes",
        "fs.s3a.multipart.threshold": "s3.multipart.threshold",
        "fs.s3a.threads.max": "s3.multipart.num-threads",
        "fs.s3a.acl.default": "s3.acl",
        "fs.s3a.buffer.dir": "s3.staging-dir",
    }

    S3_TO_HADOOP_MAP = {
        "s3.endpoint": "fs.s3a.endpoint",
        "s3.access-key-id": "fs.s3a.access.key",
        "s3.secret-access-key": "fs.s3a.secret.key",
        "s3.session-token": "fs.s3a.session.token",
        "s3.region": "fs.s3a.endpoint.region",
        "s3.path-style-access": "fs.s3a.path.style.access",
        "s3.checksum-enabled": "fs.s3a.etag.checksum.enabled",
        "s3.sse.type": "fs.s3a.server-side-encryption-algorithm",
        "s3.connect-timeout": "fs.s3a.connection.establish.timeout",
        "s3.request-timeout": "fs.s3a.connection.timeout",
        "s3.connect.max-retries": "fs.s3a.attempts.maximum",
        "s3.multipart.part-size-bytes": "fs.s3a.multipart.size",
        "s3.multipart.threshold": "fs.s3a.multipart.threshold",
        "s3.multipart.num-threads": "fs.s3a.threads.max",
        "s3.delete.num-threads": "fs.s3a.threads.max",
        "s3.acl": "fs.s3a.acl.default",
        "s3.staging-dir": "fs.s3a.buffer.dir",
    }

    @staticmethod
    def _parse_hadoop_size(size_str: str) -> str:
        if not size_str:
            return size_str
        match = re.match(r'^(\d+)\s*(?:([kKmMgGtTpP])[bB]?|[bB])?$', str(size_str).strip())
        if not match:
            return str(size_str)
        
        val, suffix = match.groups()
        val = int(val)
        if suffix:
            suffix = suffix.upper()
            if suffix == 'K': val *= 1024
            elif suffix == 'M': val *= 1024**2
            elif suffix == 'G': val *= 1024**3
            elif suffix == 'T': val *= 1024**4
            elif suffix == 'P': val *= 1024**5
        return str(val)

    @staticmethod
    def _parse_hadoop_timeout_to_seconds(val: t.Any) -> str:
        raw = str(val).strip()
        match = re.match(r'^(\d+(?:\.\d+)?)\s*(ms|s|m|h|d)?$', raw, re.IGNORECASE)
        if not match:
            return raw
        num = float(match.group(1))
        unit = (match.group(2) or "ms").lower()
        if unit == "ms":
            seconds = num / 1000.0
        elif unit == "s":
            seconds = num
        elif unit == "m":
            seconds = num * 60.0
        elif unit == "h":
            seconds = num * 3600.0
        elif unit == "d":
            seconds = num * 86400.0
        else:
            return raw
        return str(int(seconds)) if seconds.is_integer() else str(seconds)

    @staticmethod
    def _seconds_to_hadoop_ms(val: t.Any) -> str:
        raw = str(val).strip()
        try:
            return str(int(round(float(raw) * 1000)))
        except ValueError:
            return raw

    @classmethod
    def sync_inplace(cls, hadoop_properties: t.Dict[str, str], s3_properties: t.Dict[str, str]) -> None:
        """
        Cross-pollinates missing properties between a Hadoop configuration dictionary 
        and a S3 configuration dictionary in-place.
        """
        # 1. Sync from Hadoop -> S3
        has_s3_region = s3_properties.get("s3.region") is not None or s3_properties.get("client.region") is not None
        has_s3_threads = (
            s3_properties.get("s3.multipart.num-threads") is not None
            or s3_properties.get("s3.delete.num-threads") is not None
        )
        has_hadoop_sse_key = (
            hadoop_properties.get("fs.s3a.server-side-encryption.key") is not None
            or hadoop_properties.get("fs.s3a.server-side-encryption.custom.key") is not None
        )
        for h_k, h_v in list(hadoop_properties.items()):
            if h_v is None:
                continue
            if h_k == "fs.s3a.endpoint.region" and has_s3_region:
                continue
            if h_k == "fs.s3a.threads.max" and has_s3_threads:
                continue
            if h_k in cls.HADOOP_TO_S3_MAP:
                s3_k = cls.HADOOP_TO_S3_MAP[h_k]
                if s3_k not in s3_properties or s3_properties[s3_k] is None:
                    if h_k in ("fs.s3a.multipart.size", "fs.s3a.multipart.threshold"):
                        s3_properties[s3_k] = cls._parse_hadoop_size(h_v)
                    elif h_k in ("fs.s3a.connection.establish.timeout", "fs.s3a.connection.timeout"):
                        s3_properties[s3_k] = cls._parse_hadoop_timeout_to_seconds(h_v)
                    elif h_k == "fs.s3a.endpoint":
                        ep = str(h_v).strip()
                        if ep and "://" not in ep:
                            raw_ssl = hadoop_properties.get("fs.s3a.connection.ssl.enabled")
                            ssl_enabled = True if raw_ssl is None else str(raw_ssl).strip().lower() == "true"
                            ep = f"{'https' if ssl_enabled else 'http'}://{ep}"
                        s3_properties[s3_k] = ep
                    else:
                        s3_properties[s3_k] = h_v

        if "s3.sse.key" not in s3_properties or s3_properties["s3.sse.key"] is None:
            h_sse_type = str(
                hadoop_properties.get("fs.s3a.server-side-encryption-algorithm")
                or s3_properties.get("s3.sse.type")
                or ""
            ).strip().upper()
            primary_key, fallback_key = (
                ("fs.s3a.server-side-encryption.custom.key", "fs.s3a.server-side-encryption.key")
                if h_sse_type == "SSE-C"
                else ("fs.s3a.server-side-encryption.key", "fs.s3a.server-side-encryption.custom.key")
            )
            sse_val = hadoop_properties.get(primary_key)
            if sse_val is None:
                sse_val = hadoop_properties.get(fallback_key)
            if sse_val is not None:
                s3_properties["s3.sse.key"] = sse_val

        # Hadoop's thread pool maps to two separate thread pools in Iceberg
        if not has_s3_threads and "fs.s3a.threads.max" in hadoop_properties and hadoop_properties["fs.s3a.threads.max"] is not None:
            if "s3.delete.num-threads" not in s3_properties or s3_properties["s3.delete.num-threads"] is None:
                s3_properties["s3.delete.num-threads"] = hadoop_properties["fs.s3a.threads.max"]

        anon_providers = [
            "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",
            "software.amazon.awssdk.auth.credentials.AnonymousCredentialsProvider",
        ]
        s3_anon_val = s3_properties.get("s3.anonymous")
        explicit_s3_anon_false = (
            s3_anon_val is not None and str(s3_anon_val).strip().lower() == "false"
        )
        is_s3_anon = (
            s3_anon_val is not None and str(s3_anon_val).strip().lower() == "true"
        ) or (
            not explicit_s3_anon_false
            and s3_properties.get("s3.access-key-id") == ""
        )
        is_anon_context = (
            hadoop_properties.get("fs.s3a.aws.credentials.provider") in anon_providers
            or is_s3_anon
        )

        # 2. Sync from S3 -> Hadoop
        for s3_k, s3_v in list(s3_properties.items()):
            if s3_v is None:
                continue
            if is_anon_context and s3_k in ("s3.access-key-id", "s3.secret-access-key") and str(s3_v) == "":
                continue
            if s3_k in cls.S3_TO_HADOOP_MAP:
                h_k = cls.S3_TO_HADOOP_MAP[s3_k]
                if h_k not in hadoop_properties or hadoop_properties[h_k] is None:
                    if s3_k in ("s3.connect-timeout", "s3.request-timeout"):
                        hadoop_properties[h_k] = cls._seconds_to_hadoop_ms(s3_v)
                    else:
                        hadoop_properties[h_k] = str(s3_v)

        if s3_properties.get("client.region") is not None and (
            "fs.s3a.endpoint.region" not in hadoop_properties or hadoop_properties["fs.s3a.endpoint.region"] is None
        ):
            hadoop_properties["fs.s3a.endpoint.region"] = str(s3_properties["client.region"])

        # Iceberg's unified SSE key maps to two different keys in Hadoop depending on the SSE algorithm
        if s3_properties.get("s3.sse.key") is not None and not has_hadoop_sse_key:
            sse_type = str(s3_properties.get("s3.sse.type", "")).strip().upper()
            target_key = (
                "fs.s3a.server-side-encryption.custom.key"
                if sse_type == "SSE-C"
                else "fs.s3a.server-side-encryption.key"
            )
            if target_key not in hadoop_properties or hadoop_properties[target_key] is None:
                hadoop_properties[target_key] = s3_properties["s3.sse.key"]

        # 3. Handle special multi-variable mapping: Proxy Configuration
        # Hadoop -> S3 Proxy
        if s3_properties.get("s3.proxy-uri") is None and "fs.s3a.proxy.host" in hadoop_properties:
            raw_proxy_host = hadoop_properties["fs.s3a.proxy.host"]
            proxy_host = str(raw_proxy_host).strip() if raw_proxy_host is not None else ""
            if proxy_host:
                raw_port = hadoop_properties.get("fs.s3a.proxy.port", "")
                proxy_port = str(raw_port).strip() if raw_port is not None else ""
                raw_user = hadoop_properties.get("fs.s3a.proxy.username", "")
                proxy_user = str(raw_user) if raw_user is not None and str(raw_user) != "" else ""
                raw_pass = hadoop_properties.get("fs.s3a.proxy.password", "")
                proxy_pass = str(raw_pass) if raw_pass is not None and str(raw_pass) != "" else ""
                enc_user = quote(proxy_user, safe="") if proxy_user else ""
                enc_pass = quote(proxy_pass, safe="") if proxy_pass else ""
                auth = f"{enc_user}:{enc_pass}@" if enc_user and enc_pass else (f"{enc_user}@" if enc_user else "")
                port_str = f":{proxy_port}" if proxy_port else ""
                s3_properties["s3.proxy-uri"] = f"http://{auth}{_format_host(proxy_host)}{port_str}"

        # S3 -> Hadoop Proxy
        if s3_properties.get("s3.proxy-uri") and not hadoop_properties.get("fs.s3a.proxy.host"):
            parsed = urlparse(s3_properties["s3.proxy-uri"])
            if parsed.hostname:
                hadoop_properties["fs.s3a.proxy.host"] = parsed.hostname
            if parsed.port and hadoop_properties.get("fs.s3a.proxy.port") is None:
                hadoop_properties["fs.s3a.proxy.port"] = str(parsed.port)
            if parsed.username and hadoop_properties.get("fs.s3a.proxy.username") is None:
                hadoop_properties["fs.s3a.proxy.username"] = unquote(parsed.username)
            if parsed.password and hadoop_properties.get("fs.s3a.proxy.password") is None:
                hadoop_properties["fs.s3a.proxy.password"] = unquote(parsed.password)

        # 4. Handle special mapping: Anonymous Credentials
        # S3 -> Hadoop Anonymous
        has_hadoop_creds = bool(
            str(hadoop_properties.get("fs.s3a.access.key") or "").strip()
            and str(hadoop_properties.get("fs.s3a.secret.key") or "").strip()
        )
        if is_s3_anon and not has_hadoop_creds and not hadoop_properties.get("fs.s3a.aws.credentials.provider"):
            hadoop_properties["fs.s3a.aws.credentials.provider"] = "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider"

        # Hadoop -> S3 Anonymous
        has_s3_creds = bool(
            str(s3_properties.get("s3.access-key-id") or "").strip()
            and str(s3_properties.get("s3.secret-access-key") or "").strip()
        )
        if (
            hadoop_properties.get("fs.s3a.aws.credentials.provider") in anon_providers
            and not has_s3_creds
            and s3_properties.get("s3.anonymous") is None
        ):
            s3_properties["s3.anonymous"] = "true"
            if s3_properties.get("s3.access-key-id") is None:
                s3_properties["s3.access-key-id"] = ""
            if s3_properties.get("s3.secret-access-key") is None:
                s3_properties["s3.secret-access-key"] = ""

        # 5. Normalize Booleans in both property dicts to ensure lowercase consistency
        if s3_properties.get("s3.path-style-access") is not None:
            s3_properties["s3.path-style-access"] = (
                "true" if str(s3_properties["s3.path-style-access"]).strip().lower() == "true" else "false"
            )

        if hadoop_properties.get("fs.s3a.path.style.access") is not None:
            hadoop_properties["fs.s3a.path.style.access"] = (
                "true" if str(hadoop_properties["fs.s3a.path.style.access"]).strip().lower() == "true" else "false"
            )

        if hadoop_properties.get("fs.s3a.connection.ssl.enabled") is not None:
            hadoop_properties["fs.s3a.connection.ssl.enabled"] = (
                "true" if str(hadoop_properties["fs.s3a.connection.ssl.enabled"]).strip().lower() == "true" else "false"
            )
