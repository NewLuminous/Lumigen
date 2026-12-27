import unittest

try:
    from pyhocon import ConfigFactory
    from utils import hocon
    PYHOCON_AVAILABLE = True
except ImportError:
    PYHOCON_AVAILABLE = False


@unittest.skipUnless(PYHOCON_AVAILABLE, "pyhocon is not available")
class TestHoconUtils(unittest.TestCase):
    def test_empty_list_is_preserved(self):
        tree = hocon.build_tree({"items": []})
        self.assertIn("items", tree)
        self.assertEqual(tree["items"], [])

    def test_list_of_dicts_with_duplicate_keys_preserves_all_entries(self):
        dumped = hocon.dumps({"items": [{"a": 1}, {"a": 2}]})
        reparsed = ConfigFactory.parse_string(dumped)
        items = reparsed.get("items")
        self.assertIsInstance(items, list)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["a"], 1)
        self.assertEqual(items[1]["a"], 2)

    def test_mixed_and_nested_lists_produce_valid_hocon(self):
        dumped = hocon.dumps({"items": [{"a": 1}, "x"]})
        reparsed = ConfigFactory.parse_string(dumped)
        self.assertEqual(len(reparsed["items"]), 2)

    def test_unparsed_key_config_tree_contains_dotted_key(self):
        tree = hocon.build_tree({"fs.s3a.endpoint": "http://minio:9000"})
        self.assertEqual(tree["fs.s3a.endpoint"], "http://minio:9000")
        self.assertIn("fs.s3a.endpoint", tree)

    def test_unparsed_key_config_tree_pop_dotted_key(self):
        tree = hocon.build_tree({"fs.s3a.endpoint": "http://minio:9000"})
        self.assertEqual(tree.pop("fs.s3a.endpoint"), "http://minio:9000")
        self.assertNotIn("fs.s3a.endpoint", tree.keys())

    def test_dumps_quotes_keys_with_hocon_special_characters(self):
        for data in (
            {"key=val": 1},
            {"key:val": 1},
            {"key#comment": 1},
        ):
            with self.subTest(data=data):
                dumped = hocon.dumps(data)
                reparsed = ConfigFactory.parse_string(dumped)
                self.assertEqual(dict(reparsed.as_plain_ordered_dict()), data)

        with self.subTest(data={'a"b': 2}):
            self.assertEqual(hocon.dumps({'a"b': 2}), '"a\\"b" = 2')

    def test_dumps_escapes_keys_starting_and_ending_with_quotes(self):
        with self.subTest("inner_quotes_and_space"):
            self.assertEqual(hocon.dumps({'"a" "b"': 1}), '"\\"a\\" \\"b\\"" = 1')

        with self.subTest("literal_quoted_key"):
            self.assertEqual(hocon.dumps({'"quoted"': 1}), '"\\"quoted\\"" = 1')


if __name__ == "__main__":
    unittest.main()
