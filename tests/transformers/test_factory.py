import unittest

from transformers.factory import get_transformer_registry, transformer_factory
from transformers.sql import SQL


class TestTransformerFactory(unittest.TestCase):
    def test_get_transformer_registry_mutation_does_not_corrupt_cache(self):
        self.addCleanup(get_transformer_registry.cache_clear)
        get_transformer_registry.cache_clear()

        registry = get_transformer_registry()
        self.assertIn("SQL", registry)

        try:
            del registry["SQL"]
        except TypeError:
            # Returning an immutable mapping (e.g., MappingProxyType) is also valid.
            pass

        self.assertIn("SQL", get_transformer_registry())
        self.assertIsInstance(transformer_factory("SQL"), SQL)


if __name__ == "__main__":
    unittest.main()
