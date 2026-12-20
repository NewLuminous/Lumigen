from __future__ import annotations
import codecs
import typing as t
import io
import os
import re
import tarfile
import tempfile
import zipfile
import pandas as pd
import csv

if t.TYPE_CHECKING:
    from fsspec import AbstractFileSystem
    from engines.fs.request_parser import FileOptions

from engines.fs.handlers.base import BaseFileHandler


class CSVFileHandler(BaseFileHandler):
    USES_COMPRESSION_EXTENSION = True
    DEFAULT_CHUNK_SIZE = 100_000  # Number of rows per streamed chunk
    _PREFIX_PROBE_BYTES = 64 * 1024
    _COPY_CHUNK_BYTES = 8 * 1024 * 1024
    _TAR_SPOOL_MAX_BYTES = 16 * 1024 * 1024
    SUPPORTED_COMPRESSION_CODECS = {"gzip", "bz2", "zip", "xz", "zstd", "tar"}
    _STREAMABLE_COMPRESSION_CODECS = frozenset({"gzip", "bz2", "xz", "zstd"})
    _TMP_STAGING_RE = re.compile(r"^[0-9a-f]{32}-(.*)\.tmp(\.[^.]+)$")

    @classmethod
    def _default_archive_member_name(cls, read_path: str, archive_ext: str) -> str:
        base = os.path.basename(read_path)
        if base.lower().endswith(archive_ext):
            inner = base[: -len(archive_ext)]
            if inner:
                base = inner
        m = cls._TMP_STAGING_RE.match(base)
        if m and m.group(1):
            base = f"{m.group(1)}{m.group(2)}"
        return base or "data.csv"

    def _read_and_validate_csv_prefix(
        self,
        src_f: t.Any,
        read_path: str,
        read_params: t.Dict[str, t.Any],
        clean_df: pd.DataFrame,
        options: t.Optional[FileOptions],
        is_header_present: bool,
    ) -> t.Tuple[bool, t.List[bytes]]:
        encoding = read_params["encoding"]
        row_delim_str = options.row_delimiter if (options and options.row_delimiter) else "\n"
        quote_char = read_params["quotechar"]
        escape_char = read_params.get("escapechar")
        use_escape = bool(escape_char and escape_char != quote_char)
        comment_char = options.csv_comment_char if options else None
        sep_val = read_params["sep"]
        sep_char = sep_val if (isinstance(sep_val, str) and len(sep_val) == 1) else None
        term_char = "\n" if row_delim_str in ("\n", "\r\n") else (row_delim_str if len(row_delim_str) == 1 else None)

        special_in_quote = quote_char + (escape_char if use_escape else "")
        special_out_quote = (term_char or "") + (sep_char or "") + quote_char + (escape_char if use_escape else "") + (comment_char or "")
        in_quote_re = re.compile("[" + re.escape(special_in_quote) + "]")
        out_quote_re = re.compile("[" + re.escape(special_out_quote) + "]") if term_char is not None else None

        decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        buffered_chunks: t.List[bytes] = []
        decoded_prefix_parts: t.List[str] = []
        probe_size = self._PREFIX_PROBE_BYTES

        in_quote = False
        pending_quote_close = False
        escaped = False
        at_line_start = True
        at_field_start = True
        saw_leading_ws = False
        in_comment = False
        has_content = False
        completed_records = 0
        overlap = ""

        while completed_records < 1:
            chunk = src_f.read(probe_size)
            if not chunk:
                break
            buffered_chunks.append(chunk)
            probe_size = min(probe_size * 2, self._COPY_CHUNK_BYTES)
            text = decoder.decode(chunk, final=False)
            if not text:
                continue

            if term_char is not None and out_quote_re is not None:
                pos = 0
                n = len(text)
                while pos < n and completed_records < 1:
                    if pending_quote_close:
                        pending_quote_close = False
                        if text[pos] == quote_char:
                            in_quote = True
                            pos += 1
                            continue
                        in_quote = False
                        at_field_start = False
                    if in_comment:
                        nl = text.find(term_char, pos)
                        if nl < 0:
                            break
                        pos = nl + 1
                        in_comment = False
                        at_line_start = True
                        at_field_start = True
                        saw_leading_ws = False
                        if has_content:
                            completed_records += 1
                            has_content = False
                        continue
                    if at_line_start:
                        ch = text[pos]
                        if (ch == " " or ch == "\t") and ch != sep_char:
                            saw_leading_ws = True
                            pos += 1
                            continue
                        if term_char == "\n" and ch == "\r":
                            pos += 1
                            continue
                        if ch == term_char:
                            saw_leading_ws = False
                            pos += 1
                            continue
                        if comment_char and ch == comment_char and not saw_leading_ws:
                            in_comment = True
                            has_content = False
                            pos += 1
                            continue
                        at_line_start = False
                        has_content = True
                        at_field_start = not saw_leading_ws
                        saw_leading_ws = False
                    if escaped:
                        escaped = False
                        pos += 1
                        continue
                    if in_quote:
                        m = in_quote_re.search(text, pos)
                        if m is None:
                            break
                        pos = m.start()
                        ch = text[pos]
                        if use_escape and ch == escape_char:
                            escaped = True
                            pos += 1
                        else:
                            if pos + 1 < n:
                                if text[pos + 1] == quote_char:
                                    pos += 2
                                else:
                                    in_quote = False
                                    at_field_start = False
                                    pos += 1
                            else:
                                pending_quote_close = True
                                pos += 1
                                break
                    else:
                        m = out_quote_re.search(text, pos)
                        if m is None:
                            at_field_start = False
                            break
                        if m.start() > pos:
                            at_field_start = False
                        pos = m.start()
                        ch = text[pos]
                        if ch == term_char:
                            completed_records += 1
                            has_content = False
                            at_line_start = True
                            at_field_start = True
                            saw_leading_ws = False
                        elif sep_char and ch == sep_char:
                            at_field_start = True
                        elif ch == quote_char:
                            if at_field_start or sep_char is None:
                                in_quote = True
                            at_field_start = False
                        elif use_escape and ch == escape_char:
                            escaped = True
                            at_field_start = False
                        elif comment_char and ch == comment_char:
                            in_comment = True
                            at_field_start = False
                        pos += 1
                if completed_records >= 1:
                    decoded_prefix_parts.append(text[:pos])
                else:
                    decoded_prefix_parts.append(text)
            else:
                prev_overlap_len = len(overlap)
                search_text = overlap + text
                if row_delim_str in search_text:
                    idx = search_text.find(row_delim_str)
                    prefix_part = search_text[:idx]
                    if not comment_char or any(
                        ln.strip() and not ln.lstrip().startswith(comment_char)
                        for ln in prefix_part.splitlines()
                    ):
                        completed_records = 1
                if completed_records >= 1:
                    end_in_text = max(0, idx + len(row_delim_str) - prev_overlap_len)
                    decoded_prefix_parts.append(text[:end_in_text])
                else:
                    decoded_prefix_parts.append(text)
                overlap = search_text[-max(len(row_delim_str) - 1, 0):] if len(row_delim_str) > 1 else ""

        if not buffered_chunks:
            return False, []

        if completed_records < 1:
            tail_decoded = decoder.decode(b"", final=True)
            if tail_decoded:
                decoded_prefix_parts.append(tail_decoded)

        schema_params = {k: v for k, v in read_params.items() if k not in ("compression", "encoding", "encoding_errors")}
        schema_params["nrows"] = 0 if is_header_present else 1
        new_cols = list(clean_df.columns)
        try:
            existing_schema_df = pd.read_csv(io.StringIO("".join(decoded_prefix_parts)), **schema_params)
            existing_cols = list(existing_schema_df.columns)
            if is_header_present:
                if [str(c) for c in existing_cols] != [str(c) for c in new_cols]:
                    raise ValueError(
                        f"Schema mismatch for CSV append in '{read_path}'.\n"
                        f"Expected: {existing_cols}\n"
                        f"Got:      {new_cols}"
                    )
            elif len(existing_cols) != len(new_cols):
                raise ValueError(
                    f"Schema mismatch for CSV append in '{read_path}'.\n"
                    f"Expected {len(existing_cols)} columns, got {len(new_cols)}."
                )
        except pd.errors.EmptyDataError:
            return False, []

        return True, buffered_chunks

    def _copy_stream_and_append_csv(
        self,
        src_f: t.Optional[t.Any],
        out_f: t.Any,
        has_existing: bool,
        buffered_chunks: t.List[bytes],
        clean_df: pd.DataFrame,
        raw_write_params: t.Dict[str, t.Any],
        options: t.Optional[FileOptions],
    ) -> None:
        if not has_existing:
            self._write_plain_csv_df(out_f, clean_df, raw_write_params)
            return

        encoding = raw_write_params["encoding"]
        row_delim_str = options.row_delimiter if (options and options.row_delimiter) else "\n"
        bom_prefix = b""
        tail = b""
        existing_size = 0
        delim_bytes_cache: t.Optional[bytes] = None
        keep_base = max(len(row_delim_str.encode("utf-32-le")), 4)

        def _write_existing_chunk(chunk: bytes) -> None:
            nonlocal bom_prefix, tail, existing_size, delim_bytes_cache
            if existing_size < 4:
                bom_prefix = (bom_prefix + chunk)[:4]
            existing_size += len(chunk)
            if delim_bytes_cache is None and existing_size >= 4:
                delim_bytes_cache = self._encode_for_append(row_delim_str, encoding, bom_prefix)
            keep = max(len(delim_bytes_cache) if delim_bytes_cache else 0, keep_base)
            tail = (tail + chunk)[-keep:]
            out_f.write(chunk)

        for chunk in buffered_chunks:
            _write_existing_chunk(chunk)

        if src_f is not None and not getattr(src_f, "closed", False):
            while True:
                chunk = src_f.read(self._COPY_CHUNK_BYTES)
                if not chunk:
                    break
                _write_existing_chunk(chunk)

        if existing_size > 0:
            row_delim = (
                delim_bytes_cache
                if delim_bytes_cache is not None
                else self._encode_for_append(row_delim_str, encoding, bom_prefix)
            )
            if len(row_delim) > 0 and not tail.endswith(row_delim):
                out_f.write(row_delim)
            append_params = raw_write_params.copy()
            append_params["header"] = False
            append_params.pop("encoding", None)
            self._write_append_csv_chunks(out_f, clean_df, append_params, encoding, bom_prefix)
        else:
            self._write_plain_csv_df(out_f, clean_df, raw_write_params)

    @classmethod
    def _is_tsv_path(cls, file_path: str) -> bool:
        basename = os.path.basename(file_path.lower())
        base_no_ext, ext = os.path.splitext(basename)
        if ext in cls._COMPRESSION_EXTENSIONS:
            _, ext = os.path.splitext(base_no_ext)
        return ext in (".tsv", ".tab")

    def _write_plain_csv_df(self, out_f: t.Any, clean_df: pd.DataFrame, write_params: t.Dict[str, t.Any]) -> None:
        """
        Writes a DataFrame to a binary stream, ensuring UTF-16/UTF-32/UTF-8-SIG
        emit their BOM even on non-seekable streams (e.g. s3fs.S3File).
        """
        encoding = write_params["encoding"]
        norm = self._canonical_encoding(encoding)
        if norm in ("utf-16", "utf-32", "utf-8-sig") and not write_params.get("compression"):
            str_params = {k: v for k, v in write_params.items() if k != "encoding"}
            if clean_df.empty:
                out_f.write(clean_df.to_csv(**str_params).encode(encoding))
                return
            bom_prefix = b""
            for start in range(0, len(clean_df), self.DEFAULT_CHUNK_SIZE):
                chunk = clean_df.iloc[start : start + self.DEFAULT_CHUNK_SIZE]
                if start == 0:
                    encoded = chunk.to_csv(**str_params).encode(encoding)
                    bom_prefix = encoded[:4]
                    out_f.write(encoded)
                else:
                    chunk_params = str_params.copy()
                    chunk_params["header"] = False
                    out_f.write(self._encode_for_append(chunk.to_csv(**chunk_params), encoding, bom_prefix))
            return
        clean_df.to_csv(out_f, **write_params)

    def _write_append_csv_chunks(
        self,
        out_f: t.Any,
        clean_df: pd.DataFrame,
        append_params: t.Dict[str, t.Any],
        encoding: str,
        bom_prefix: bytes,
    ) -> None:
        if clean_df.empty:
            return
        for start in range(0, len(clean_df), self.DEFAULT_CHUNK_SIZE):
            chunk = clean_df.iloc[start : start + self.DEFAULT_CHUNK_SIZE]
            append_str = chunk.to_csv(**append_params)
            out_f.write(self._encode_for_append(append_str, encoding, bom_prefix))

    def read(
        self, fs: AbstractFileSystem, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str
    ) -> t.Iterator[pd.DataFrame]:
        read_params = self._get_read_params(file_path, options)
        read_params["chunksize"] = self.DEFAULT_CHUNK_SIZE
        try:
            with fs.open(file_path, "rb") as f:
                reader = pd.read_csv(f, **read_params)
                for chunk in reader:
                    yield chunk
        except pd.errors.EmptyDataError:
            return

    def describe(
        self, fs: AbstractFileSystem, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str
    ) -> t.Optional[pd.DataFrame]:
        """
        Extracts only 1 row of data for lightweight schema inference.
        """
        read_params = self._get_read_params(file_path, options)
        read_params["nrows"] = 1
        try:
            with fs.open(file_path, "rb") as f:
                df = pd.read_csv(f, **read_params)
                return df
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def _write_impl(
        self, fs: AbstractFileSystem, df: pd.DataFrame, write_path: str, options: t.Optional[FileOptions], metadata_prefix: str
    ) -> pd.DataFrame:
        clean_df = self._drop_metadata_columns(df, metadata_prefix)
        write_params = self._get_write_params(write_path, options)
        compression = write_params.get("compression")

        if compression in self._STREAMABLE_COMPRESSION_CODECS:
            raw_write_params = {k: v for k, v in write_params.items() if k != "compression"}
            with fs.open(write_path, "wb", compression=compression) as f:
                self._write_plain_csv_df(f, clean_df, raw_write_params)
        elif compression == "zip":
            raw_write_params = {k: v for k, v in write_params.items() if k != "compression"}
            member_name = self._default_archive_member_name(write_path, ".zip")
            with fs.open(write_path, "wb") as out_f:
                with zipfile.ZipFile(out_f, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
                    with out_zf.open(member_name, "w") as out_member:
                        self._write_plain_csv_df(out_member, clean_df, raw_write_params)
        elif compression == "tar":
            raw_write_params = {k: v for k, v in write_params.items() if k != "compression"}
            member_name = self._default_archive_member_name(write_path, ".tar")
            with tempfile.SpooledTemporaryFile(max_size=self._TAR_SPOOL_MAX_BYTES) as spooled:
                self._write_plain_csv_df(spooled, clean_df, raw_write_params)
                member_size = spooled.tell()
                spooled.seek(0)
                tar_info = tarfile.TarInfo(name=member_name)
                tar_info.size = member_size
                with fs.open(write_path, "wb") as out_f:
                    with tarfile.open(fileobj=out_f, mode="w|") as out_tf:
                        out_tf.addfile(tar_info, spooled)
        else:
            with fs.open(write_path, "wb") as f:
                self._write_plain_csv_df(f, clean_df, write_params)

        return clean_df

    def _append_impl(
        self, fs: AbstractFileSystem, df: pd.DataFrame, read_path: str, write_path: str, options: t.Optional[FileOptions], metadata_prefix: str
    ) -> pd.DataFrame:
        clean_df = self._drop_metadata_columns(df, metadata_prefix)
        write_params = self._get_write_params(write_path, options)

        is_header_present = options.header if options is not None else True
        compression = write_params.get("compression")
        read_params = self._get_read_params(read_path, options)
        new_cols = list(clean_df.columns)

        if not compression:
            # Plain CSV: open read_path once to validate schema and stream bytes directly to write_path
            has_existing = True
            bom_prefix = b""
            in_f = None
            try:
                in_f = fs.open(read_path, "rb")
                bom_prefix = in_f.read(4)
                if not bom_prefix:
                    has_existing = False
                else:
                    in_f.seek(0)
                    read_params["nrows"] = 0 if is_header_present else 1
                    try:
                        existing_schema_df: pd.DataFrame = pd.read_csv(in_f, **read_params)
                        existing_cols = list(existing_schema_df.columns)
                        if is_header_present:
                            if [str(c) for c in existing_cols] != [str(c) for c in new_cols]:
                                raise ValueError(
                                    f"Schema mismatch for CSV append in '{read_path}'.\n"
                                    f"Expected: {existing_cols}\n"
                                    f"Got:      {new_cols}"
                                )
                        elif len(existing_cols) != len(new_cols):
                            raise ValueError(
                                f"Schema mismatch for CSV append in '{read_path}'.\n"
                                f"Expected {len(existing_cols)} columns, got {len(new_cols)}."
                            )
                    except pd.errors.EmptyDataError:
                        has_existing = False
            except FileNotFoundError:
                has_existing = False
            except EOFError:
                if in_f is not None:
                    try:
                        in_f.close()
                    except Exception:
                        pass
                    in_f = None
                try:
                    if not bom_prefix and fs.size(read_path) == 0:
                        has_existing = False
                    else:
                        raise
                except (FileNotFoundError, OSError):
                    raise
            except Exception:
                if in_f is not None:
                    try:
                        in_f.close()
                    except Exception:
                        pass
                raise

            try:
                if has_existing:
                    encoding = write_params["encoding"]
                    row_delim_str = options.row_delimiter if (options and options.row_delimiter) else "\n"
                    row_delim = self._encode_for_append(row_delim_str, encoding, bom_prefix)
                    delim_len = len(row_delim)
                    tail = b""

                    if in_f is not None and not getattr(in_f, "closed", False):
                        in_f.seek(0)
                        src_f = in_f
                        close_src = False
                    else:
                        src_f = fs.open(read_path, "rb")
                        close_src = True

                    try:
                        with fs.open(write_path, "wb") as out_f:
                            while True:
                                chunk = src_f.read(self._COPY_CHUNK_BYTES)
                                if not chunk:
                                    break
                                out_f.write(chunk)
                                if delim_len > 0:
                                    tail = (tail + chunk)[-delim_len:]

                            if delim_len > 0 and tail != row_delim:
                                out_f.write(row_delim)

                            append_params = write_params.copy()
                            append_params["header"] = False
                            append_params.pop("encoding", None)
                            self._write_append_csv_chunks(out_f, clean_df, append_params, encoding, bom_prefix)
                    finally:
                        if close_src:
                            src_f.close()
                else:
                    with fs.open(write_path, "wb") as out_f:
                        self._write_plain_csv_df(out_f, clean_df, write_params)
            finally:
                if in_f is not None:
                    try:
                        in_f.close()
                    except Exception:
                        pass

            return clean_df

        # Streamable compressed CSV (.gz, .bz2, .xz, .zstd): single-open incremental prefix validation and raw byte streaming copy
        if compression in self._STREAMABLE_COMPRESSION_CODECS:
            raw_write_params = {k: v for k, v in write_params.items() if k != "compression"}
            has_existing = True
            buffered_chunks: t.List[bytes] = []
            src_f = None
            try:
                src_f = fs.open(read_path, "rb", compression=compression)
                has_existing, buffered_chunks = self._read_and_validate_csv_prefix(
                    src_f, read_path, read_params, clean_df, options, is_header_present
                )
            except FileNotFoundError:
                has_existing = False
            except EOFError:
                if src_f is not None:
                    try:
                        src_f.close()
                    except Exception:
                        pass
                    src_f = None
                try:
                    if not buffered_chunks and fs.size(read_path) == 0:
                        has_existing = False
                    else:
                        raise
                except (FileNotFoundError, OSError):
                    raise
            except Exception:
                if src_f is not None:
                    try:
                        src_f.close()
                    except Exception:
                        pass
                raise

            try:
                with fs.open(write_path, "wb", compression=compression) as out_f:
                    self._copy_stream_and_append_csv(
                        src_f, out_f, has_existing, buffered_chunks, clean_df, raw_write_params, options
                    )
            finally:
                if src_f is not None:
                    try:
                        src_f.close()
                    except Exception:
                        pass

            return clean_df

        # Archive-container compressed CSV (.zip, .tar): stream raw member bytes without Pandas round-trip
        raw_write_params = {k: v for k, v in write_params.items() if k != "compression"}
        if compression == "zip":
            member_name = self._default_archive_member_name(read_path, ".zip")
            has_existing = False
            buffered_chunks = []
            in_f = None
            in_zf = None
            src_f = None
            try:
                in_f = fs.open(read_path, "rb")
                peek = in_f.read(1)
                if peek:
                    in_f.seek(0)
                    in_zf = zipfile.ZipFile(in_f, "r")
                    file_info = next((zi for zi in in_zf.infolist() if not zi.is_dir()), None)
                    if file_info is not None:
                        member_name = file_info.filename
                        src_f = in_zf.open(file_info, "r")
                        has_existing, buffered_chunks = self._read_and_validate_csv_prefix(
                            src_f, read_path, read_params, clean_df, options, is_header_present
                        )
            except FileNotFoundError:
                has_existing = False
            except EOFError:
                for closable in (src_f, in_zf, in_f):
                    if closable is not None:
                        try:
                            closable.close()
                        except Exception:
                            pass
                src_f = in_zf = in_f = None
                try:
                    if not buffered_chunks and fs.size(read_path) == 0:
                        has_existing = False
                    else:
                        raise
                except (FileNotFoundError, OSError):
                    raise
            except Exception:
                for closable in (src_f, in_zf, in_f):
                    if closable is not None:
                        try:
                            closable.close()
                        except Exception:
                            pass
                raise

            try:
                with fs.open(write_path, "wb") as out_f:
                    with zipfile.ZipFile(out_f, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
                        with out_zf.open(member_name, "w") as out_member:
                            self._copy_stream_and_append_csv(
                                src_f, out_member, has_existing, buffered_chunks, clean_df, raw_write_params, options
                            )
            finally:
                for closable in (src_f, in_zf, in_f):
                    if closable is not None:
                        try:
                            closable.close()
                        except Exception:
                            pass

            return clean_df

        if compression == "tar":
            member_name = self._default_archive_member_name(read_path, ".tar")
            has_existing = False
            buffered_chunks = []
            in_f = None
            in_tf = None
            src_f = None
            try:
                in_f = fs.open(read_path, "rb")
                peek = in_f.read(1)
                if peek:
                    in_f.seek(0)
                    in_tf = tarfile.open(fileobj=in_f, mode="r:*")
                    member = next((m for m in in_tf.getmembers() if m.isfile()), None)
                    if member is not None:
                        member_name = member.name
                        src_f = in_tf.extractfile(member)
                        if src_f is not None:
                            has_existing, buffered_chunks = self._read_and_validate_csv_prefix(
                                src_f, read_path, read_params, clean_df, options, is_header_present
                            )
            except FileNotFoundError:
                has_existing = False
            except EOFError:
                for closable in (src_f, in_tf, in_f):
                    if closable is not None:
                        try:
                            closable.close()
                        except Exception:
                            pass
                src_f = in_tf = in_f = None
                try:
                    if not buffered_chunks and fs.size(read_path) == 0:
                        has_existing = False
                    else:
                        raise
                except (FileNotFoundError, OSError):
                    raise
            except Exception:
                for closable in (src_f, in_tf, in_f):
                    if closable is not None:
                        try:
                            closable.close()
                        except Exception:
                            pass
                raise

            try:
                with tempfile.SpooledTemporaryFile(max_size=self._TAR_SPOOL_MAX_BYTES) as spooled:
                    self._copy_stream_and_append_csv(
                        src_f, spooled, has_existing, buffered_chunks, clean_df, raw_write_params, options
                    )
                    member_size = spooled.tell()
                    spooled.seek(0)
                    tar_info = tarfile.TarInfo(name=member_name)
                    tar_info.size = member_size
                    with fs.open(write_path, "wb") as out_f:
                        with tarfile.open(fileobj=out_f, mode="w|") as out_tf:
                            out_tf.addfile(tar_info, spooled)
            finally:
                for closable in (src_f, in_tf, in_f):
                    if closable is not None:
                        try:
                            closable.close()
                        except Exception:
                            pass

            return clean_df

        raise ValueError(f"Unsupported compression codec '{compression}' for CSV append.")

    def _get_read_params(self, file_path: str, options: t.Optional[FileOptions]) -> t.Dict[str, t.Any]:
        is_tsv = self._is_tsv_path(file_path)
        if is_tsv and (not options or options.field_delimiter == ","):
            sep_val = "\t"
        else:
            sep_val = options.field_delimiter if (options and options.field_delimiter) else ","

        quote_char = options.csv_quote_char if (options and options.csv_quote_char) else '"'
        raw_escape = options.csv_escape_char if (options and options.csv_escape_char) else "\\"
        escape_char = None if raw_escape == quote_char else raw_escape

        # Reference: https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
        params: t.Dict[str, t.Any] = {
            "sep": sep_val,
            "header": 0 if (options.header if options is not None else True) else None,
            "index_col": False,  # Explicitly prevents first column from becoming index
            "encoding": options.encoding if (options and options.encoding) else "utf-8",
            "encoding_errors": "replace",
            "quotechar": quote_char,
            "escapechar": escape_char,
            "doublequote": True,
            # Treat empty strings and explicit null markers as NaN
            "na_values": [""],
            "keep_default_na": True,
        }

        if options and options.row_delimiter and len(options.row_delimiter) == 1 and options.row_delimiter != "\n":
            params["lineterminator"] = options.row_delimiter

        compression = self._resolve_compression(file_path, options, self.SUPPORTED_COMPRESSION_CODECS)
        if compression:
            params["compression"] = compression

        if options and options.csv_comment_char:
            params["comment"] = options.csv_comment_char

        if options and options.csv_on_bad_lines:
            params["on_bad_lines"] = options.csv_on_bad_lines

        return params

    def _get_write_params(self, file_path: str, options: t.Optional[FileOptions]) -> t.Dict[str, t.Any]:
        is_tsv = self._is_tsv_path(file_path)
        if is_tsv and (not options or options.field_delimiter == ","):
            sep_val = "\t"
        else:
            sep_val = options.field_delimiter if (options and options.field_delimiter) else ","

        quote_char = options.csv_quote_char if (options and options.csv_quote_char) else '"'
        raw_escape = options.csv_escape_char if (options and options.csv_escape_char) else "\\"
        escape_char = None if raw_escape == quote_char else raw_escape

        # Reference: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
        params: t.Dict[str, t.Any] = {
            "sep": sep_val,
            "header": options.header if options is not None else True,
            "index": False,
            "encoding": options.encoding if (options and options.encoding) else "utf-8",
            "quotechar": quote_char,
            "escapechar": escape_char,
            "na_rep": "",
            # If escapechar is given, use escapechar; otherwise double the quotes
            "doublequote": True,
            "quoting": csv.QUOTE_MINIMAL,
        }

        if options and options.row_delimiter:
            params["lineterminator"] = options.row_delimiter

        compression = self._resolve_compression(file_path, options, self.SUPPORTED_COMPRESSION_CODECS)
        if compression:
            params["compression"] = compression

        return params