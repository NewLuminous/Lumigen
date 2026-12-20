from __future__ import annotations
import typing as t
import io
from itertools import islice
import pandas as pd

if t.TYPE_CHECKING:
    from fsspec import AbstractFileSystem
    from engines.fs.request_parser import FileOptions

from engines.fs.handlers.base import BaseFileHandler


class TextFileHandler(BaseFileHandler):
    USES_COMPRESSION_EXTENSION = True
    DEFAULT_CHUNK_SIZE = 100_000  # number of lines
    _STREAM_READ_CHARS = 1_048_576
    _COPY_CHUNK_BYTES = 8 * 1024 * 1024
    COLUMN_NAME = "value"
    SUPPORTED_COMPRESSION_CODECS = {"gzip", "bz2", "xz", "zstd"}

    @staticmethod
    def _format_df_lines(clean_df: pd.DataFrame, row_delim: str, col_delim: str) -> str:
        if clean_df.empty:
            return ""
        if clean_df.shape[1] == 1:
            return row_delim.join(clean_df.iloc[:, 0].astype(str)) + row_delim
        return row_delim.join(
            col_delim.join(row) for row in zip(*(clean_df.iloc[:, i].astype(str) for i in range(clean_df.shape[1])))
        ) + row_delim

    @classmethod
    def _bom_length(cls, encoding: str, bom_prefix: bytes) -> int:
        norm = cls._canonical_encoding(encoding)
        if norm == "utf-32" and bom_prefix.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
            return 4
        if norm == "utf-8-sig" and bom_prefix.startswith(b"\xef\xbb\xbf"):
            return 3
        if norm == "utf-16" and bom_prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
            return 2
        return 0

    def read(self, fs: AbstractFileSystem, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> t.Iterator[pd.DataFrame]:
        """
        Reads raw text files line-by-line (or split by custom row_delimiter).
        """
        row_delim = options.row_delimiter if (options and options.row_delimiter) else '\n'
        encoding = options.encoding if (options and options.encoding) else "utf-8"
        compression = self._resolve_compression(file_path, options, self.SUPPORTED_COMPRESSION_CODECS)

        if row_delim == "\n":
            with fs.open(file_path, "rt", encoding=encoding, compression=compression, errors="replace", newline=None) as f:
                while True:
                    lines = list(islice(f, self.DEFAULT_CHUNK_SIZE))
                    if not lines:
                        break
                    cleaned_lines = [line.rstrip("\n") for line in lines]
                    yield pd.DataFrame({self.COLUMN_NAME: cleaned_lines})
            return

        with fs.open(file_path, "rt", encoding=encoding, compression=compression, errors="replace", newline="") as f:
            pending: t.List[str] = []
            overlap_len = max(0, len(row_delim) - 1)
            prev_tail = ""
            batch: t.List[str] = []
            while True:
                chunk = f.read(self._STREAM_READ_CHARS)
                if not chunk:
                    break
                search_buf = prev_tail + chunk
                if row_delim in search_buf:
                    full_str = "".join(pending) + chunk
                    pending.clear()
                    parts = full_str.split(row_delim)
                    rem = parts.pop()
                    if rem:
                        pending.append(rem)
                    prev_tail = rem[-overlap_len:] if overlap_len else ""
                    for part in parts:
                        batch.append(part)
                        if len(batch) >= self.DEFAULT_CHUNK_SIZE:
                            yield pd.DataFrame({self.COLUMN_NAME: batch})
                            batch = []
                else:
                    pending.append(chunk)
                    prev_tail = search_buf[-overlap_len:] if overlap_len else ""
            if pending:
                rem = "".join(pending)
                if rem:
                    batch.append(rem)
            if batch:
                yield pd.DataFrame({self.COLUMN_NAME: batch})

    def describe(self, fs: AbstractFileSystem, file_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> t.Optional[pd.DataFrame]:
        return pd.DataFrame({self.COLUMN_NAME: [""]})

    def _write_df_chunks(
        self,
        out_f: t.Any,
        clean_df: pd.DataFrame,
        row_delim: str,
        col_delim: str,
        encoding: str,
        bom_prefix: bytes = b"",
    ) -> None:
        if clean_df.empty:
            return
        for start in range(0, len(clean_df), self.DEFAULT_CHUNK_SIZE):
            chunk_text = self._format_df_lines(
                clean_df.iloc[start : start + self.DEFAULT_CHUNK_SIZE], row_delim, col_delim
            )
            if bom_prefix:
                out_f.write(self._encode_for_append(chunk_text, encoding, bom_prefix))
            else:
                encoded = chunk_text.encode(encoding)
                bom_prefix = encoded[:4]
                out_f.write(encoded)

    def _write_impl(self, fs: AbstractFileSystem, df: pd.DataFrame, write_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> pd.DataFrame:
        clean_df = t.cast("pd.DataFrame", self._drop_metadata_columns(df, metadata_prefix))
        
        row_delim = options.row_delimiter if (options and options.row_delimiter) else '\n'
        col_delim = options.field_delimiter if (options and options.field_delimiter) else ','
        encoding = options.encoding if (options and options.encoding) else "utf-8"
        compression = self._resolve_compression(write_path, options, self.SUPPORTED_COMPRESSION_CODECS)

        with fs.open(write_path, "wb", compression=compression) as f:
            self._write_df_chunks(f, clean_df, row_delim, col_delim, encoding)

        return clean_df

    def _append_impl(self, fs: AbstractFileSystem, df: pd.DataFrame, read_path: str, write_path: str, options: t.Optional[FileOptions], metadata_prefix: str) -> pd.DataFrame:
        clean_df = t.cast("pd.DataFrame", self._drop_metadata_columns(df, metadata_prefix))
        
        row_delim = options.row_delimiter if (options and options.row_delimiter) else "\n"
        col_delim = options.field_delimiter if (options and options.field_delimiter) else ","
        encoding = options.encoding if (options and options.encoding) else "utf-8"
        read_compression = self._resolve_compression(read_path, options, self.SUPPORTED_COMPRESSION_CODECS)
        write_compression = self._resolve_compression(write_path, options, self.SUPPORTED_COMPRESSION_CODECS)

        tail_keep = max(len(row_delim.encode("utf-32-le")), 4)
        bom_prefix = b""
        tail = b""
        existing_size = 0

        with fs.open(write_path, "wb", compression=write_compression) as out_f:
            try:
                with fs.open(read_path, "rb", compression=read_compression) as in_f:
                    while True:
                        chunk = in_f.read(self._COPY_CHUNK_BYTES)
                        if not chunk:
                            break
                        if existing_size < 4:
                            bom_prefix = (bom_prefix + chunk)[:4]
                        existing_size += len(chunk)
                        tail = (tail + chunk)[-tail_keep:]
                        out_f.write(chunk)
            except FileNotFoundError:
                pass
            except EOFError:
                if existing_size == 0:
                    try:
                        if fs.size(read_path) != 0:
                            raise
                    except (FileNotFoundError, OSError):
                        raise
                else:
                    raise

            if not clean_df.empty:
                bom_len = self._bom_length(encoding, bom_prefix)
                if existing_size > bom_len:
                    delim_bytes = self._encode_for_append(row_delim, encoding, bom_prefix)
                    if not tail.endswith(delim_bytes):
                        out_f.write(delim_bytes)
                self._write_df_chunks(out_f, clean_df, row_delim, col_delim, encoding, bom_prefix=bom_prefix)

        return clean_df