import unittest

from engines.kafka.kafka_utils import InvalidTopicException, TopicValidator


class TestTopicValidator(unittest.TestCase):
    def test_detect_invalid_topic_over_max_length_returns_reason(self):
        reason = TopicValidator.detect_invalid_topic("a" * 250)
        self.assertIsInstance(reason, str)
        self.assertIn("249", reason)

    def test_is_valid_over_max_length_returns_false(self):
        self.assertFalse(TopicValidator.is_valid("a" * 250))

    def test_validate_over_max_length_raises_invalid_topic_exception(self):
        with self.assertRaises(InvalidTopicException):
            TopicValidator.validate("a" * 250)

    def test_valid_and_invalid_topic_names(self):
        for valid in ("events", "my-topic.v1_0", "a" * 249, "__consumer_offsets"):
            with self.subTest(valid=valid):
                self.assertTrue(TopicValidator.is_valid(valid))
                TopicValidator.validate(valid)

        for invalid in ("", ".", "..", "orders\n", "bad topic", "topic$1", "a" * 250):
            with self.subTest(invalid=invalid):
                self.assertFalse(TopicValidator.is_valid(invalid))
                with self.assertRaises(InvalidTopicException):
                    TopicValidator.validate(invalid)

    def test_internal_topics_is_immutable_and_collision_chars(self):
        self.assertIsInstance(TopicValidator.INTERNAL_TOPICS, frozenset)
        self.assertTrue(TopicValidator.is_internal("__consumer_offsets"))
        self.assertFalse(TopicValidator.is_internal("orders"))
        self.assertTrue(TopicValidator.has_collision_chars("a.b"))
        self.assertTrue(TopicValidator.has_collision_chars("a_b"))
        self.assertFalse(TopicValidator.has_collision_chars("a-b"))


if __name__ == "__main__":
    unittest.main()
