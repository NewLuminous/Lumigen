import typing as t
from pathlib import Path
import tempfile
import shutil
import pyspark.sql
import pandas as pd
import logging

from transformers.base import AbstractTransformerDecorator
from utils.errors import InvalidParameterError, TransformerError, UnsupportedDataFrameError

logger = logging.getLogger(__name__)


class ForeachBatch(AbstractTransformerDecorator):
    kwargs: t.Optional[t.Dict[str, t.Any]] = None

    def transform(self,
                  df,
                  foreach_batch_func: t.Optional[t.Callable[[t.Any, int], None]] = None,
                  checkpoint_location: t.Optional[str] = None,
                  trigger_interval: t.Optional[int] = 5,
                  *args, **kwargs):
        """
        Terminal operation for streaming data frames.
        Call a custom function in every micro-batch and start the streaming computation.
        This method DOES NOT apply downstream callbacks itself. Instead, it
        injects the callback-aware function into `foreachBatch` function.

        Parameters
        ----------
        df: A data frame.
        foreach_batch_func: function to process every micro-batch. Must have 2 parameters: the data itself and the batch identifier.
        checkpoint_location: the location to store checkpoint information in the file system (e.g. HDFS)
        trigger_interval: a processing time interval in second(s).

        Returns
        -------
        None.
        """
        if foreach_batch_func is None:
            foreach_batch_func = self.foreach_batch_func
        df = super().transform(df, *args, **kwargs)

        self.kwargs = kwargs
        if isinstance(df, pd.DataFrame):
            # For non-Spark DataFrames, just run the function once as a batch.
            return foreach_batch_func(df, -1)

        if not isinstance(df, pyspark.sql.DataFrame):
            raise UnsupportedDataFrameError(f"DataFrame type `{type(df).__name__}` not supported.")

        if not df.isStreaming:
            # For non-streaming Spark DataFrames, run once as a batch.
            return foreach_batch_func(df, 0)

        if trigger_interval is not None and (isinstance(trigger_interval, bool) or trigger_interval <= 0):
            raise InvalidParameterError(f"`trigger_interval` must be positive, got {trigger_interval}.")

        temp_dir_to_clean = None
        if not checkpoint_location or (isinstance(checkpoint_location, str) and not checkpoint_location.strip()):
            try:
                temp_dir_to_clean = tempfile.mkdtemp(prefix="spark-tmp-ckpt_")
                checkpoint_location = Path(temp_dir_to_clean).as_uri()
                logger.info(f"No checkpointLocation provided. Created temporary checkpoint directory: {checkpoint_location}")
            except Exception as e:
                logger.error("Failed to create temporary checkpoint directory.", exc_info=True)
                raise TransformerError("Could not create a temporary directory for Spark checkpointing.") from e
            
        try:
            writer = (
                df.writeStream
                .option("checkpointLocation", checkpoint_location)
                .outputMode("append")
            )
            if trigger_interval is not None:
                writer = writer.trigger(processingTime=f"{trigger_interval} seconds")
            query = writer.foreachBatch(foreach_batch_func).start()
            logger.info(f"Spark streaming query '{query.name}' started. Awaiting termination...")
            query.awaitTermination()
            logger.info(f"Spark streaming query '{query.name}' terminated normally.")
        finally:
            if temp_dir_to_clean:
                try:
                    logger.info(f"Cleaning up temporary checkpoint directory: {temp_dir_to_clean}")
                    shutil.rmtree(temp_dir_to_clean)
                    logger.debug("Temporary directory successfully removed.")
                except Exception as e:
                    logger.warning(
                        f"Failed to clean up temporary checkpoint directory: {temp_dir_to_clean}. "
                        f"Manual cleanup may be required. Error: {e}"
                    )
        return None
    
    def foreach_batch_func(self, df, batch_id: int) -> t.Any:
        return df

    def foreach_batch_func_and_callback(self, df, batch_id: int) -> None:
        df = self.foreach_batch_func(df, batch_id)
        
        return self._apply_callbacks(df)

    def transform_and_callback(
        self,
        df,
        foreach_batch_func: t.Optional[t.Callable[[t.Any, int], t.Any]] = None,
        checkpoint_location: t.Optional[str] = None,
        trigger_interval: t.Optional[int] = 5,
        *args,
        **kwargs,
    ):
        if foreach_batch_func is None:
            callback_func = self.foreach_batch_func_and_callback
        else:
            def callback_func(batch_df, batch_id: int):
                batch_df = foreach_batch_func(batch_df, batch_id)
                return self._apply_callbacks(batch_df)

        return self.transform(
            df,
            callback_func,
            checkpoint_location,
            trigger_interval,
            *args,
            **kwargs,
        )