import unittest

from transformers.base import IdentityTransformer
from transformers.pipeline import TransformationPipeline
from utils.errors import TransformerError


class TestAbstractTransformer(unittest.TestCase):
    def test_chain_rejects_self_cycle(self):
        with self.subTest("direct_chain"):
            t = IdentityTransformer()
            with self.assertRaises(TransformerError):
                t.chain(t)

        with self.subTest("via_pipeline"):
            t = IdentityTransformer()
            pipeline = TransformationPipeline().add_transformer(t)
            with self.assertRaises(TransformerError):
                pipeline.add_transformer(t)


if __name__ == "__main__":
    unittest.main()
