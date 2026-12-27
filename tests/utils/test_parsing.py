import unittest
from utils.parsing import extract_params, extract_name_wo_params


class TestParsing(unittest.TestCase):
    def test_extract_params_angle_brackets(self):
        self.assertEqual(extract_params("array<int, string>"), ["int", "string"])

    def test_extract_params_parentheses(self):
        self.assertEqual(extract_params("decimal(10, 2)"), ["10", "2"])

    def test_extract_params_square_brackets(self):
        self.assertEqual(extract_params("list[int, float, str]"), ["int", "float", "str"])

    def test_extract_params_curly_braces(self):
        self.assertEqual(extract_params("map{key, value}"), ["key", "value"])

    def test_extract_params_whitespace_trimming(self):
        self.assertEqual(extract_params("decimal(  18 ,  4  )"), ["18", "4"])

    def test_extract_params_empty_brackets(self):
        self.assertEqual(extract_params("array<>"), [])
        self.assertEqual(extract_params("dummy()"), [])

    def test_extract_params_no_brackets(self):
        self.assertEqual(extract_params("varchar"), [])
        self.assertEqual(extract_params("int"), [])

    def test_extract_params_single_param(self):
        self.assertEqual(extract_params("array<string>"), ["string"])

    def test_extract_params_nested_brackets(self):
        self.assertEqual(extract_params("array<array<int>>"), ["array<int>"])
        self.assertEqual(extract_params("map<string, decimal(10, 2)>"), ["string", "decimal(10, 2)"])
        self.assertEqual(
            extract_params("map<string, map<string, array<int>>>"),
            ["string", "map<string, array<int>>"],
        )

    def test_extract_name_wo_params_with_brackets(self):
        self.assertEqual(extract_name_wo_params("array<int, string>"), "array")
        self.assertEqual(extract_name_wo_params("decimal(10, 2)"), "decimal")
        self.assertEqual(extract_name_wo_params("map{k, v}"), "map")
        self.assertEqual(extract_name_wo_params("list[float]"), "list")

    def test_extract_name_wo_params_without_brackets(self):
        self.assertEqual(extract_name_wo_params("varchar"), "varchar")
        self.assertEqual(extract_name_wo_params("  bigint  "), "bigint")

    def test_extract_name_wo_params_with_newlines(self):
        self.assertEqual(extract_name_wo_params("\ndecimal(10, 2)"), "decimal")
        self.assertEqual(extract_name_wo_params("struct\n<a: int>"), "struct")

    def test_extract_params_ignores_commas_inside_quotes(self):
        self.assertEqual(extract_params("enum('a,b', 'c')"), ["'a,b'", "'c'"])
        self.assertEqual(extract_params("struct<`a,b`: string, c: int>"), ["`a,b`: string", "c: int"])

    def test_extract_name_wo_params_ignores_brackets_inside_quotes(self):
        self.assertEqual(extract_name_wo_params("`my(type)`(10)"), "`my(type)`")

    def test_extract_name_wo_params_preserves_trailing_type_modifiers(self):
        self.assertEqual(extract_name_wo_params("timestamp(6) with time zone"), "timestamp with time zone")

    def test_extract_name_wo_params_strips_multiple_parameter_groups(self):
        self.assertEqual(extract_name_wo_params("interval day(2) to second(6)"), "interval day to second")


if __name__ == "__main__":
    unittest.main()

