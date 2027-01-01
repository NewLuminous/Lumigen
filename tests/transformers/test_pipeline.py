import unittest

import pandas as pd

from transformers.base import AbstractTransformer, IdentityTransformer
from transformers.pipeline import TransformationPipeline
from utils.errors import TransformerError


class TestTransformationPipeline(unittest.TestCase):
    def test_add_accepts_none_for_optional_args_and_kwargs(self):
        df = pd.DataFrame({"x": [1]})
        cases = [
            ("pre_df_args=None", {"pre_df_args": None, "post_df_args": [], "kwargs": {}}),
            ("post_df_args=None", {"pre_df_args": [], "post_df_args": None, "kwargs": {}}),
            ("kwargs=None", {"pre_df_args": [], "post_df_args": [], "kwargs": None}),
            ("all_none", {"pre_df_args": None, "post_df_args": None, "kwargs": None}),
        ]
        for label, opts in cases:
            with self.subTest(label):
                calls = []

                def fn(*args, **kw):
                    calls.append((args, kw))
                    return args[0]

                pipeline = TransformationPipeline().add(fn, **opts)
                pipeline.apply(df)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][0], (df,))
                self.assertEqual(calls[0][1], {})

    def test_add_snapshots_mutable_args_and_kwargs_against_later_mutation(self):
        df = pd.DataFrame({"x": [1]})
        received = []

        def fn(prefix, frame, suffix, flag=0):
            received.append((prefix, suffix, flag))
            return frame

        pre = ["a"]
        post = ["b"]
        kw = {"flag": 1}

        pipeline = TransformationPipeline().add(fn, pre_df_args=pre, post_df_args=post, kwargs=kw)

        pre.append("extra")
        post.clear()
        kw["flag"] = 99

        pipeline.apply(df)
        self.assertEqual(received, [("a", "b", 1)])

    def test_add_transformer_chain_returning_none_preserves_tail_and_names_offending_tail(self):
        class BrokenTailTransformer(AbstractTransformer):
            def transform(self, df, *args, **kwargs):
                return df

            def chain(self, other, *transform_args, **transform_kwargs):
                return None

        broken = BrokenTailTransformer()
        pipeline = TransformationPipeline()
        pipeline.add_transformer(broken)

        with self.assertRaises(TransformerError) as ctx:
            pipeline.add_transformer(IdentityTransformer())

        self.assertIn("BrokenTailTransformer", str(ctx.exception))
        self.assertNotIn("IdentityTransformer", str(ctx.exception))
        self.assertIs(pipeline._tail, broken)

        # Pipeline tail should remain intact so subsequent add() calls do not hit NoneType.
        pipeline.add(lambda frame: frame)


if __name__ == "__main__":
    unittest.main()
