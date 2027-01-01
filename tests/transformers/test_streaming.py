import unittest
from unittest.mock import MagicMock

import pandas as pd
import pyspark.sql as pyspark_sql

from transformers.pipeline import TransformationPipeline
from transformers.streaming import ForeachBatch
from utils.errors import InvalidParameterError, UnsupportedDataFrameError


class TestForeachBatch(unittest.TestCase):
    def test_transform_and_callback_accepts_custom_foreach_batch_func_kwarg_and_runs_callbacks(self):
        df = pd.DataFrame({"a": [1, 2]})

        def custom_fn(frame, batch_id):
            out = frame.copy()
            out["tag"] = f"batch_{batch_id}"
            return out

        with self.subTest("direct_transform_and_callback"):
            seen = []
            fb = ForeachBatch()
            fb.add_callback(lambda frame: (seen.append(frame.to_dict("records")) or frame))
            fb.transform_and_callback(df, foreach_batch_func=custom_fn)
            self.assertEqual(seen, [[{"a": 1, "tag": "batch_-1"}, {"a": 2, "tag": "batch_-1"}]])

        with self.subTest("via_transformation_pipeline"):
            seen = []

            def downstream(frame):
                seen.append(frame.to_dict("records"))
                return frame

            pipeline = (
                TransformationPipeline()
                .add_transformer(ForeachBatch(), foreach_batch_func=custom_fn)
                .add(downstream)
            )
            pipeline.apply(df)
            self.assertEqual(seen, [[{"a": 1, "tag": "batch_-1"}, {"a": 2, "tag": "batch_-1"}]])

    def test_transform_and_callback_accepts_positional_args_without_type_error(self):
        called = []

        def custom_fn(frame, bid):
            called.append(bid)
            return frame

        ForeachBatch().transform_and_callback(pd.DataFrame({"a": [1]}), custom_fn)
        self.assertEqual(called, [-1])

    def test_foreach_batch_invokes_custom_func_positionally_for_non_streaming_dfs(self):
        received = []

        def process(batch_df, epoch_id):
            received.append(epoch_id)
            return batch_df

        pdf = pd.DataFrame({"a": [1]})
        mock_static_spark_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_static_spark_df.isStreaming = False

        ForeachBatch().transform(pdf, foreach_batch_func=process)
        ForeachBatch().transform(mock_static_spark_df, foreach_batch_func=process)

        self.assertEqual(received, [-1, 0])

    def test_chain_returns_other_so_nested_foreach_batch_wraps_downstream_callbacks(self):
        events = []

        class RecordingForeachBatch(ForeachBatch):
            def foreach_batch_func_and_callback(self, df, batch_id: int):
                events.append("enter")
                res = self._apply_callbacks(df)
                events.append("exit")
                return res

        fb1 = ForeachBatch()
        chain_target = RecordingForeachBatch()
        self.assertIs(fb1.chain(chain_target), chain_target)

        inner = RecordingForeachBatch()

        def sink(frame):
            events.append("sink")
            return frame

        pipeline = (
            TransformationPipeline()
            .add_transformer(ForeachBatch())
            .add_transformer(inner)
            .add(sink)
        )
        pipeline.apply(pd.DataFrame({"a": [1]}))

        self.assertEqual(events, ["enter", "sink", "exit"])

    def test_trigger_interval_none_does_not_pass_none_seconds_to_spark(self):
        mock_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_df.isStreaming = True
        writer = MagicMock()
        query = MagicMock()
        query.name = "test_query"
        mock_df.writeStream = writer
        writer.option.return_value = writer
        writer.outputMode.return_value = writer
        writer.trigger.return_value = writer
        writer.foreachBatch.return_value = writer
        writer.start.return_value = query

        ForeachBatch().transform(
            mock_df,
            checkpoint_location="file:///tmp/ckpt",
            trigger_interval=None,
        )

        for call in writer.trigger.call_args_list:
            if "processingTime" in call.kwargs:
                self.assertNotIn("None", str(call.kwargs["processingTime"]))

    def test_unsupported_dataframe_raises_unsupported_dataframe_error(self):
        with self.assertRaises(UnsupportedDataFrameError):
            ForeachBatch().transform({"not": "a_df"})

    def test_trigger_interval_bool_raises_invalid_parameter_error(self):
        mock_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_df.isStreaming = True
        writer = MagicMock()
        query = MagicMock()
        query.name = "test_query"
        mock_df.writeStream = writer
        writer.option.return_value = writer
        writer.outputMode.return_value = writer
        writer.trigger.return_value = writer
        writer.foreachBatch.return_value = writer
        writer.start.return_value = query

        with self.assertRaises(InvalidParameterError):
            ForeachBatch().transform(
                mock_df,
                checkpoint_location="file:///tmp/ckpt",
                trigger_interval=True,
            )

        for call in writer.trigger.call_args_list:
            self.assertNotIn("True", str(call.kwargs.get("processingTime", "")))

    def test_whitespace_checkpoint_location_creates_temp_checkpoint_dir(self):
        mock_df = MagicMock(spec=pyspark_sql.DataFrame)
        mock_df.isStreaming = True
        writer = MagicMock()
        query = MagicMock()
        query.name = "test_query"
        mock_df.writeStream = writer
        writer.option.return_value = writer
        writer.outputMode.return_value = writer
        writer.trigger.return_value = writer
        writer.foreachBatch.return_value = writer
        writer.start.return_value = query

        ForeachBatch().transform(
            mock_df,
            checkpoint_location="   ",
            trigger_interval=5,
        )

        ckpt_args = [
            call.args[1]
            for call in writer.option.call_args_list
            if len(call.args) >= 2 and call.args[0] == "checkpointLocation"
        ]
        self.assertEqual(len(ckpt_args), 1)
        self.assertNotEqual(ckpt_args[0].strip(), "")
        self.assertTrue(ckpt_args[0].startswith("file://"))


if __name__ == "__main__":
    unittest.main()
