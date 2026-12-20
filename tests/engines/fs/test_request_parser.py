import json
import unittest

from engines.fs.request_parser import FileOperationType, FileRequestParser, RequestParseError


class TestFileRequestParser(unittest.TestCase):
    def test_parse_rejects_non_positive_concurrency(self):
        for concurrency in (0, -2):
            with self.subTest(concurrency=concurrency):
                req = json.dumps({
                    "operation": "read",
                    "file_path": "/a.csv",
                    "concurrency": concurrency,
                })
                with self.assertRaises(RequestParseError):
                    FileRequestParser.parse(req)

    def test_parse_rejects_negative_excel_skip_rows(self):
        req = json.dumps({
            "operation": "read",
            "file_path": "/a.xlsx",
            "options": {"excel_skip_rows": -1},
        })
        with self.assertRaises(RequestParseError):
            FileRequestParser.parse(req)

    def test_parse_requires_file_path_for_write_and_append(self):
        for op in ("write", "append"):
            with self.subTest(operation=op):
                req = json.dumps({
                    "operation": op,
                    "file_pattern": "/out.csv",
                })
                with self.assertRaises(RequestParseError):
                    FileRequestParser.parse(req)

    def test_parse_normalizes_operation_case_consistently(self):
        cases = {
            "DELETE": FileOperationType.REMOVE,
            "READ": FileOperationType.READ,
            "WRITE": FileOperationType.WRITE,
            "APPEND": FileOperationType.APPEND,
            "REMOVE": FileOperationType.REMOVE,
            "DESCRIBE": FileOperationType.DESCRIBE,
            "LIST": FileOperationType.LIST,
        }
        for op_str, expected in cases.items():
            with self.subTest(operation=op_str):
                req = json.dumps({
                    "operation": op_str,
                    "file_path": "/a.csv",
                })
                parsed = FileRequestParser.parse(req)
                self.assertEqual(parsed.operation, expected)

    def test_parse_rejects_multichar_csv_char_options(self):
        for field, val in (
            ("csv_quote_char", '""'),
            ("csv_escape_char", "\\\\"),
            ("csv_comment_char", "##"),
        ):
            with self.subTest(field=field, val=val):
                req = json.dumps({
                    "operation": "read",
                    "file_path": "/a.csv",
                    "options": {field: val},
                })
                with self.assertRaises(RequestParseError):
                    FileRequestParser.parse(req)
