import io
import unittest

try:
    from ruamel.yaml.constructor import DuplicateKeyError
    from utils import yaml as lyaml
    from utils.errors import DPError

    RUAMEL_AVAILABLE = True
except ImportError:
    RUAMEL_AVAILABLE = False


@unittest.skipUnless(RUAMEL_AVAILABLE, "ruamel.yaml is not available")
class TestYamlUtils(unittest.TestCase):
    def test_load_and_dump_roundtrip(self):
        data = {"a": 1, "nested": {"b": [True, "text"]}}
        dumped = lyaml.dump(data)
        self.assertIsInstance(dumped, str)
        self.assertEqual(lyaml.load(dumped), data)

    def test_load_empty_raises_dp_error_or_returns_empty_dict(self):
        with self.assertRaises(DPError):
            lyaml.load("")
        self.assertEqual(lyaml.load("", raise_if_empty=False), {})

    def test_load_rejects_duplicate_keys_by_default(self):
        with self.assertRaises(DuplicateKeyError):
            lyaml.load("a: 1\na: 2", allow_duplicate_keys=False)

    def test_dump_writes_to_falsy_stream_object(self):
        class FalsyStream(io.StringIO):
            def __bool__(self):
                return False

        buf = FalsyStream()
        ret = lyaml.dump({"a": 1}, stream=buf)
        self.assertIsNone(ret)
        self.assertEqual(lyaml.load(buf.getvalue()), {"a": 1})


if __name__ == "__main__":
    unittest.main()
