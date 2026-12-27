"""Unit tests for ``engines.iceberg.catalog.nessie.models``."""

import unittest

from engines.iceberg.catalog.nessie.models import (
    ReferenceInfo,
    TableReference,
    parse_iso_duration,
    timestamp_to_nessie,
    to_path_string_ref,
)


class TestNessieModels(unittest.TestCase):
    def test_to_path_string_ref_detached_without_hash_must_not_return_empty_string(self):
        """Bug: models.py:303-317 returns '' for ('DETACHED', None).

        Live Nessie 2.2.0 impact: GET /api/v2/trees/ hits getAllReferences
        and returns {'references': [...]} without 'reference', crashing with
        KeyError: 'reference'.
        """
        with self.assertRaises(ValueError):
            to_path_string_ref("DETACHED", None)

    def test_to_path_string_ref_rejects_detached_with_relative_only_spec(self):
        """Bug: models.py:303-318 returns '@~1' for ('DETACHED', '~1').

        Live Nessie 2.2.0 impact: GET /api/v2/trees/@~1/entries and /history
        return HTTP 400: 'Expected/Youngest hash must contain a starting commit ID.'
        """
        with self.assertRaises(ValueError):
            to_path_string_ref("DETACHED", "~1")

    def test_table_reference_parse_epoch_ms_as_timestamp_not_hash(self):
        """Bug: models.py:515-520 matches 13-digit epoch-ms against HASH_RAW_REGEX.

        Live Nessie 2.2.0 impact (v2 & v1): sends odd-length 13-char string as
        a commit hash and fails with HTTP 400:
        'hash length needs to be a multiple of two, was 13'.
        """
        epoch_ms = "1798281672171"
        parsed = TableReference.parse(f"ns.tt_tbl#{epoch_ms}")
        self.assertIsNone(parsed.hash, f"Epoch-ms timestamp misparsed as commit hash: {parsed!r}")
        self.assertEqual(parsed.timestamp, epoch_ms)

    def test_table_reference_parse_individually_quoted_namespace_and_table(self):
        """Bug: models.py:480-489 strips only outer quotes on '`ns`.`tbl@branch`'.

        Live Nessie 2.2.0 impact: load_table("`ns`.`tbl@branch`") and
        load_table("'ns'.'tbl@branch'") leave embedded quote characters in
        TableReference.name and fail with NoSuchTableError.
        """
        for raw in ("`ns`.`tbl@branch`", "'ns'.'tbl@branch'"):
            with self.subTest(raw=raw):
                parsed = TableReference.parse(raw)
                self.assertEqual(parsed.name, "ns.tbl")
                self.assertEqual(parsed.reference, "branch")

    def test_timestamp_to_nessie_rejects_negative_epoch_ms(self):
        """Bug: models.py:444-447 accepts negative integers via int(raw).

        Nessie RELATIVE_COMMIT_SPEC_RAW_REGEX only permits unsigned digits [0-9]+.
        """
        with self.assertRaises(ValueError):
            timestamp_to_nessie("-100")

    def test_timestamp_to_nessie_accepts_nanosecond_and_variable_iso_fractions(self):
        """Bug: models.py:451-455 relies on Python 3.10 datetime.fromisoformat().

        Live Nessie 2.2.0 returns 9-digit nanosecond commitTime values like
        '2026-12-26T11:54:20.983388512Z', which raise ValueError, breaking
        load_table('ns.tbl#<commitTime>'). Variable-length fractions (.5Z, .51Z)
        and compact offsets (+0200) also fail.
        """
        cases = [
            ("2026-12-26T11:54:20.983388512Z", "*2026-12-26T11:54:20.983388512Z"),
            ("2026-12-26T04:32:52.5Z", "*2026-12-26T04:32:52.5Z"),
            ("2026-12-26T04:32:52.51Z", "*2026-12-26T04:32:52.51Z"),
            ("2026-12-26T04:32:52+0200", "*2026-12-26T02:32:52Z"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(timestamp_to_nessie(raw), expected)

    def test_table_reference_parse_unquotes_identifier_before_at_or_hash(self):
        """Bug: models.py:482-511 leaves quotes when '@' or '#' follows a closing quote.

        Live Nessie 2.2.0 confirmed NoSuchTableError on:
        - `ns`.`tbl`@branch -> name='ns.`tbl`'
        - `tbl`@branch -> name='`tbl`'
        - 'ns'.'tbl'@branch -> name="ns.'tbl'"
        - `ns`.`tbl`#<hash> -> name='ns.`tbl`'
        """
        hash_val = "a" * 64
        cases = [
            ("`ns`.`tbl`@branch", "ns.tbl", "branch", None),
            ("`tbl`@branch", "tbl", "branch", None),
            ("'ns'.'tbl'@branch", "ns.tbl", "branch", None),
            (f"`ns`.`tbl`#{hash_val}", "ns.tbl", None, hash_val),
        ]
        for raw, exp_name, exp_ref, exp_hash in cases:
            with self.subTest(raw=raw):
                parsed = TableReference.parse(raw)
                self.assertEqual(parsed.name, exp_name)
                self.assertEqual(parsed.reference, exp_ref)
                self.assertEqual(parsed.hash, exp_hash)

    def test_parse_iso_duration_rejects_dangling_t_and_non_finite_values(self):
        """Bug: models.py:67-71, 102-119 accepts 'P1DT', '-P1DT', 'nan', 'inf', '-inf'."""
        for bad in ("P1DT", "-P1DT", "nan", float("nan"), "inf", float("inf"), "-inf"):
            with self.subTest(duration=bad):
                with self.assertRaises(ValueError):
                    parse_iso_duration(bad)

    def test_reference_info_detached_to_dict_omits_name(self):
        """Bug: models.py:372-380 includes 'name': 'DETACHED' in serialized DETACHED refs.

        Mirrors upstream Detached.java:46-50 where getName() is annotated with @JsonIgnore.
        """
        data = ReferenceInfo(type="DETACHED", name="DETACHED", hash="a" * 64).to_dict()
        self.assertNotIn("name", data)


if __name__ == "__main__":
    unittest.main()
