"""Unit tests for ``engines.iceberg.catalog.nessie.catalog``."""

import time
import unittest
from unittest.mock import MagicMock, patch

from pyiceberg.exceptions import BadRequestError
from pyiceberg.schema import Schema
from pyiceberg.types import IntegerType, NestedField, StringType
from pyiceberg.view.metadata import SQLViewRepresentation, ViewRepresentation, ViewVersion

from engines.iceberg.catalog.nessie.catalog import (
    NessieCatalog,
    _append_view_version,
    _new_view_metadata,
    _parse_timeout_ms,
    _resolve_uri_and_api_version,
)
from engines.iceberg.catalog.nessie.models import ReferenceInfo

HASH_A = "a" * 64
HASH_B = "b" * 64

SCHEMA = Schema(
    NestedField(1, "id", IntegerType(), required=False),
    NestedField(2, "name", StringType(), required=False),
)


def _make_catalog(ref: str = "main", ref_hash: str | None = None) -> NessieCatalog:
    props = {
        "uri": "http://localhost:19120/api/v2",
        "warehouse": "s3://bucket/wh",
        "ref": ref,
        "s3.anonymous": "true",
    }
    if ref_hash:
        props["ref.hash"] = ref_hash
    return NessieCatalog("test_nessie", **props)


def _view_version(sql: str = "SELECT 1 AS id") -> ViewVersion:
    return ViewVersion(
        version_id=1,
        schema_id=0,
        timestamp_ms=int(time.time() * 1000),
        summary={"engine-name": "test"},
        representations=[ViewRepresentation(SQLViewRepresentation(type="sql", sql=sql, dialect="spark"))],
        default_namespace=("ns",),
    )


def _mock_resp(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock(status_code=status_code)
    resp.json.return_value = payload
    resp.reason = ""
    resp.text = str(payload)
    return resp


class TestNessieCatalog(unittest.TestCase):
    def test_table_exists_with_multiple_at_signs_returns_bool_not_value_error(self):
        """Bug: catalog.py:557-590 calls TableReference.parse on tuple identifiers.

        Live Nessie 2.2.0 confirmed: table_exists(('ns', 'a@b@c')) raises
        ValueError: Illegal table reference syntax instead of returning bool.
        """
        cat = _make_catalog()
        with patch.object(cat._client, "get_content", return_value=(None, None)):
            self.assertFalse(cat.table_exists(("ns", "a@b@c")))

    def test_view_exists_with_multiple_at_signs_returns_bool_not_value_error(self):
        """Bug: catalog.py:1201 calls _parse_read_identifier on tuple identifiers.

        Live Nessie 2.2.0 confirmed: view_exists(('ns', 'a@b@c')) raises
        ValueError: Illegal table reference syntax instead of returning bool.
        """
        cat = _make_catalog()
        with patch.object(cat._client, "get_content", return_value=(None, None)):
            self.assertFalse(cat.view_exists(("ns", "a@b@c")))

    def test_create_table_with_at_sign_in_name_loads_created_table(self):
        """Bug: catalog.py:773 calls self.load_table(('ns', 'user@domain')) after commit.

        Live Nessie 2.2.0 confirmed: commits ('ns', 'user@domain') then crashes
        with NessieReferenceNotFoundError: Named reference 'domain' not found,
        leaving an orphaned table in Nessie.
        """
        cat = _make_catalog()
        fake_io = MagicMock()
        fake_io.new_output.return_value.create.return_value.__enter__.return_value = MagicMock()
        ref_info = ReferenceInfo(type="BRANCH", name="main", hash=HASH_A)
        committed_keys: list[tuple[str, ...]] = []

        def fake_get_content(elements, ref_name, **kwargs):
            if ref_name == "domain":
                raise AssertionError(
                    f"load_table misinterpreted literal 'user@domain' as ref='domain' (key={elements})"
                )
            if tuple(elements) in committed_keys:
                return (
                    {
                        "type": "ICEBERG_TABLE",
                        "id": "cid-1",
                        "metadataLocation": "s3://bucket/wh/ns/user@domain/metadata/00000.metadata.json",
                    },
                    ref_info,
                )
            return None, ref_info

        def fake_commit(branch, expected_hash, message, ops, **kwargs):
            for op in ops:
                committed_keys.append(tuple(op["key"]["elements"]))
            return ReferenceInfo(type="BRANCH", name=branch, hash=HASH_B), {}

        with (
            patch.object(cat._client, "get_reference", return_value=ref_info),
            patch.object(cat._client, "get_multiple_contents", return_value=({}, ref_info)),
            patch.object(cat._client, "get_content", side_effect=fake_get_content),
            patch.object(cat._client, "commit_operations", side_effect=fake_commit),
            patch.object(cat, "_load_file_io", return_value=fake_io),
            patch("engines.iceberg.catalog.nessie.catalog.ToOutputFile.table_metadata"),
            patch("engines.iceberg.catalog.nessie.catalog.FromInputFile.table_metadata"),
        ):
            cat.create_table(("ns", "user@domain"), SCHEMA)

    def test_purge_table_with_at_branch_drops_on_target_branch(self):
        """Bug: catalog.py:878-882 parses '@branch' in load_table but not in drop_table.

        Live Nessie 2.2.0 confirmed: purge_table('ns.ptbl@<other_branch>')
        loads from <other_branch>, then drop_table looks up literal
        'ptbl@<other_branch>' on active ref and fails with NoSuchTableError.
        """
        cat = _make_catalog(ref="main")
        fake_table = MagicMock()
        fake_table.metadata.snapshots = []
        fake_table.metadata.metadata_log = []
        fake_table.metadata_location = "s3://bucket/wh/ns/ptbl/metadata/00000.metadata.json"

        def fake_get_content(elements, ref_name, **kwargs):
            if elements == ["ns", "ptbl"] and ref_name == "feature_branch":
                return (
                    {
                        "type": "ICEBERG_TABLE",
                        "id": "cid-p",
                        "metadataLocation": "s3://bucket/wh/ns/ptbl/metadata/00000.metadata.json",
                    },
                    ReferenceInfo("BRANCH", "feature_branch", HASH_A),
                )
            return None, None

        with (
            patch.object(cat, "load_table", return_value=fake_table),
            patch.object(cat, "_require_writable_branch", return_value=ReferenceInfo("BRANCH", "main", HASH_A)),
            patch.object(cat._client, "get_content", side_effect=fake_get_content) as mock_get,
            patch.object(
                cat._client,
                "commit_operations",
                return_value=(ReferenceInfo("BRANCH", "feature_branch", HASH_B), {}),
            ),
        ):
            cat.purge_table("ns.ptbl@feature_branch")
            called_elements, called_ref = mock_get.call_args[0][0], mock_get.call_args[0][1]
            self.assertEqual(called_elements, ["ns", "ptbl"])
            self.assertEqual(called_ref, "feature_branch")

    def test_detached_catalog_merge_reference_without_target_raises_value_error(self):
        """Bug: catalog.py:1487-1491 calls get_reference('DETACHED') -> KeyError: 'reference'.

        Live Nessie 2.2.0 confirmed: cat_det.merge_reference(other) crashes with
        KeyError: 'reference' instead of ValueError explaining DETACHED is not a branch.
        """
        cat_det = _make_catalog(ref=f"@{HASH_A}")
        cat_det._client._compat_checked = True

        def fake_get(url, **kwargs):
            return _mock_resp(
                200,
                {
                    "token": None,
                    "references": [{"type": "BRANCH", "name": "main", "hash": HASH_A}],
                    "hasMore": False,
                },
            )

        with patch.object(cat_det.session, "get", side_effect=fake_get):
            with self.assertRaises(ValueError):
                cat_det.merge_reference("feature")

    def test_create_branch_from_relative_ref_resolves_absolute_hash(self):
        """Bug: catalog.py:1426-1441 sends unresolved '~1' as source_hash to create_reference.

        Live Nessie 2.2.0 (v2 & v1) confirmed: HTTP 400 BadRequestError:
        'Target hash must contain a starting commit ID.'
        """
        cat_rel = _make_catalog(ref="main~1")
        def fake_create_ref(name, ref_type="BRANCH", *, source_ref_name=None, source_hash=None):
            if source_hash == "~1":
                raise BadRequestError(
                    "Nessie bad request (HTTP 400): Target hash must contain a starting commit ID."
                )
            return ReferenceInfo(type=ref_type, name=name, hash=source_hash)

        with (
            patch.object(cat_rel._client, "resolve_commit_hash", return_value=HASH_A),
            patch.object(cat_rel._client, "create_reference", side_effect=fake_create_ref) as mock_create,
        ):
            try:
                cat_rel.create_branch("b_from_rel")
            except BadRequestError as exc:
                self.fail(f"create_branch sent unresolved relative ref spec: {exc}")
            self.assertEqual(mock_create.call_args.kwargs.get("source_hash"), HASH_A)

    def test_replace_view_assigns_positive_ids_for_mixed_field_id_schema(self):
        """Bug: catalog.py:258-267 skips assign_fresh_schema_ids if any field_id > 0.

        Live Nessie 2.2.0 confirmed: mixed schema [(1, 'a'), (0, 'b')] preserves
        non-positive field_id=0 in the new view metadata schema.
        """
        current = _new_view_metadata(
            schema=SCHEMA,
            view_version=_view_version(),
            location="s3://bucket/wh/ns/vw_mix",
            properties={},
        )
        mixed_schema = Schema(
            NestedField(1, "a", IntegerType(), required=False),
            NestedField(0, "b", StringType(), required=False),
        )
        updated = _append_view_version(
            current,
            schema=mixed_schema,
            view_version=_view_version("SELECT 1 AS a, 'x' AS b"),
        )
        field_ids = [f.field_id for f in updated.schemas[-1].fields]
        self.assertTrue(
            all(fid > 0 for fid in field_ids),
            f"Expected all positive field IDs, got {field_ids}",
        )

    def test_ref_dash_resolves_server_default_branch(self):
        """Bug: catalog.py:424-428 resolves ref='-' to hardcoded 'main' before /config.

        When the server reports defaultBranch='trunk', cat.ref stays 'main'.
        """
        cat = _make_catalog(ref="-")

        def fake_get(url, **kwargs):
            if url.endswith("/config"):
                return _mock_resp(
                    200,
                    {
                        "defaultBranch": "trunk",
                        "minSupportedApiVersion": 1,
                        "maxSupportedApiVersion": 2,
                        "actualApiVersion": 2,
                        "specVersion": "2.2.0",
                    },
                )
            return _mock_resp(200, {"reference": {"type": "BRANCH", "name": "trunk", "hash": HASH_A}})

        with patch.object(cat.session, "get", side_effect=fake_get):
            info = cat.get_reference()

        self.assertEqual(info.name, "trunk")
        self.assertEqual(cat.ref, "trunk")

    def test_table_exists_and_view_exists_with_literal_hash_in_name(self):
        """Bug: catalog.py:553-579 calls _parse_read_identifier before literal lookup.

        Live Nessie 2.2.0 confirmed: after creating ('ns', 'item#v1') and
        ('ns', 'vw#v1'), table_exists/view_exists raise ValueError:
        Invalid timestamp value 'v1'.
        """
        cat = _make_catalog()
        cat._client._compat_checked = True

        def fake_get_content(elements, ref_name, **kwargs):
            if elements == ["ns", "item#v1"]:
                return ({"type": "ICEBERG_TABLE", "id": "t1", "metadataLocation": "s3://b/t"}, None)
            if elements == ["ns", "vw#v1"]:
                return ({"type": "ICEBERG_VIEW", "id": "v1", "metadataLocation": "s3://b/v"}, None)
            return None, None

        with patch.object(cat._client, "get_content", side_effect=fake_get_content):
            self.assertTrue(cat.table_exists(("ns", "item#v1")))
            self.assertTrue(cat.view_exists(("ns", "vw#v1")))

    def test_invalid_hash_suffix_returns_false_for_exists(self):
        """Bug: catalog.py:521-553 lets timestamp_to_nessie() raise ValueError.

        Live Nessie 2.2.0 confirmed: table_exists('ns.missing#not_a_ts') and
        view_exists('ns.missing#not_a_ts') crash with ValueError instead of
        returning False.
        """
        cat = _make_catalog()
        cat._client._compat_checked = True
        with patch.object(cat._client, "get_content", return_value=(None, None)):
            self.assertFalse(cat.table_exists("ns.missing#not_a_ts"))
            self.assertFalse(cat.view_exists("ns.missing#not_a_ts"))

    def test_lowercase_detached_without_hash_rejected_at_init(self):
        """Bug: catalog.py:370-373 checks self.ref == 'DETACHED' case-sensitively.

        Live Nessie 2.2.0 confirmed: NessieCatalog(..., ref='detached') succeeds
        at init with ref_hash=None, and with a hash fails on get_reference().
        """
        with self.assertRaises(ValueError):
            _make_catalog(ref="detached")

    def test_lowercase_detached_with_hash_get_reference_returns_detached(self):
        """Bug: catalog.py:370, 495, 1540 treat 'detached' as a named branch."""
        cat = _make_catalog(ref="detached", ref_hash=HASH_A)
        info = cat.get_reference()
        self.assertTrue(info.is_detached)
        self.assertEqual(info.hash, HASH_A)

    def test_assign_reference_accepts_relative_and_hash_string_specs(self):
        """Bug: catalog.py:1602-1620 passes target_ref verbatim to get_reference().

        Live Nessie 2.2.0 confirmed HTTP 400 on both v2 and v1 for
        assign_reference(target, f'@{HASH_A}') and assign_reference(target, 'other~1').
        """
        cat = _make_catalog()
        target_info = ReferenceInfo(type="BRANCH", name="target", hash=HASH_A)
        with (
            patch.object(cat._client, "get_reference", return_value=target_info) as mock_get_ref,
            patch.object(cat._client, "resolve_commit_hash", return_value=HASH_B),
            patch.object(cat._client, "assign_reference", return_value=ReferenceInfo("BRANCH", "target", HASH_B)),
        ):
            def strict_get_ref(name, **kwargs):
                if "@" in name or "~" in name:
                    raise BadRequestError("Hashes are not allowed when fetching a reference by name")
                return target_info

            mock_get_ref.side_effect = strict_get_ref
            res = cat.assign_reference("target", "other~1")
            self.assertEqual(res.hash, HASH_B)

    def test_create_branch_and_tag_accept_relative_source_ref(self):
        """Bug: catalog.py:1546-1584 passes 'main~1' verbatim to get_reference().

        Live Nessie 2.2.0 confirmed HTTP 400 on both v2 and v1 for
        create_branch(b, source_ref='main~1'), source_ref='main@<hash>',
        and create_tag(t, source_ref='main~1').
        """
        cat = _make_catalog()
        with (
            patch.object(
                cat._client,
                "get_reference",
                side_effect=BadRequestError("Hashes are not allowed when fetching a reference by name"),
            ),
            patch.object(cat._client, "resolve_commit_hash", return_value=HASH_A),
            patch.object(
                cat._client,
                "create_reference",
                return_value=ReferenceInfo(type="BRANCH", name="b_rel", hash=HASH_A),
            ),
        ):
            info = cat.create_branch("b_rel", source_ref="main~1")
            self.assertEqual(info.hash, HASH_A)

    def test_merge_reference_accepts_relative_from_ref(self):
        """Bug: catalog.py:1622-1657 passes from_ref='feature~1' verbatim to get_reference().

        Live Nessie 2.2.0 confirmed HTTP 400 on both v2 and v1.
        """
        cat = _make_catalog(ref="main")

        def strict_get_ref(name, **kwargs):
            if "~" in name or "@" in name:
                raise BadRequestError("Hashes are not allowed when fetching a reference by name")
            return ReferenceInfo(type="BRANCH", name=name, hash=HASH_A)

        with (
            patch.object(cat._client, "get_reference", side_effect=strict_get_ref),
            patch.object(cat._client, "resolve_commit_hash", return_value=HASH_B),
            patch.object(cat._client, "merge_reference", return_value={"wasApplied": True}),
        ):
            res = cat.merge_reference("feature~1", dry_run=True)
            self.assertTrue(res["wasApplied"])

    def test_drop_table_with_at_branch_succeeds_when_active_ref_missing(self):
        """Bug: catalog.py:976-983 does not catch NessieReferenceNotFoundError for literal probe.

        Live Nessie 2.2.0 confirmed: load_table('ns.dtbl@<other>') succeeds while
        drop_table('ns.dtbl@<other>') fails with NessieReferenceNotFoundError when
        the catalog's active ref does not exist.
        """
        from engines.iceberg.catalog.nessie.errors import NessieReferenceNotFoundError

        cat = _make_catalog(ref="nonexistent_branch")

        def fake_get_content(elements, ref_name, **kwargs):
            if ref_name == "nonexistent_branch":
                raise NessieReferenceNotFoundError("Named reference 'nonexistent_branch' not found")
            return ({"type": "ICEBERG_TABLE", "id": "cid-1", "metadataLocation": "s3://b/m"}, None)

        with (
            patch.object(cat._client, "get_content", side_effect=fake_get_content),
            patch.object(
                cat._client,
                "get_reference",
                return_value=ReferenceInfo(type="BRANCH", name="target_branch", hash=HASH_A),
            ),
            patch.object(
                cat._client,
                "commit_operations",
                return_value=(ReferenceInfo(type="BRANCH", name="target_branch", hash=HASH_B), {}),
            ),
        ):
            cat.drop_table("ns.dtbl@target_branch")

    def test_drop_view_with_at_branch_targets_specified_branch(self):
        """Bug: catalog.py:1498-1510 never parses '@branch' syntax in drop_view().

        Live Nessie 2.2.0 confirmed: view_exists('ns.dvw@<branch>') and
        load_view('ns.dvw@<branch>') succeed, while drop_view fails with
        NoSuchViewError looking for literal 'dvw@<branch>' on active ref.
        """
        cat = _make_catalog(ref="main")

        def fake_get_content(elements, ref_name, **kwargs):
            if elements == ["ns", "dvw"] and ref_name == "other_branch":
                return (
                    {"type": "ICEBERG_VIEW", "id": "vid-1", "metadataLocation": "s3://b/v"},
                    ReferenceInfo(type="BRANCH", name="other_branch", hash=HASH_A),
                )
            return None, None

        with (
            patch.object(cat._client, "get_content", side_effect=fake_get_content),
            patch.object(
                cat._client,
                "get_reference",
                return_value=ReferenceInfo(type="BRANCH", name="other_branch", hash=HASH_A),
            ),
            patch.object(
                cat._client,
                "commit_operations",
                return_value=(ReferenceInfo(type="BRANCH", name="other_branch", hash=HASH_B), {}),
            ) as mock_commit,
        ):
            cat.drop_view("ns.dvw@other_branch")
            self.assertEqual(mock_commit.call_args[0][0], "other_branch")

    def test_detached_catalog_load_table_with_timestamp_preserves_starting_hash(self):
        """Bug: catalog.py:520-526 drops self.ref_hash for '#<timestamp>' on DETACHED catalog.

        Live Nessie 2.2.0 confirmed: sends '@*<epoch_ms>' without starting commit ID
        and fails with HTTP 400: 'Expected hash must contain a starting commit ID.'
        """
        cat_det = _make_catalog(ref=f"@{HASH_A}")
        ts = "2026-12-26T11:54:20Z"
        captured: list[tuple[str, str | None]] = []

        def fake_get_content(elements, ref_name, *, hash_on_ref=None, **kwargs):
            if any("#" in el for el in elements):
                return None, None
            captured.append((ref_name, hash_on_ref))
            if ref_name == "DETACHED" and hash_on_ref and hash_on_ref.startswith("*"):
                raise BadRequestError("Expected hash must contain a starting commit ID.")
            return (
                {"type": "ICEBERG_TABLE", "id": "t1", "metadataLocation": "s3://b/m"},
                ReferenceInfo(type="DETACHED", name="DETACHED", hash=HASH_A),
            )

        with (
            patch.object(cat_det._client, "get_content", side_effect=fake_get_content),
            patch.object(cat_det, "_load_file_io", return_value=MagicMock()),
            patch("engines.iceberg.catalog.nessie.catalog.FromInputFile.table_metadata"),
        ):
            cat_det.load_table(f"ns.base_tbl#{ts}")
        self.assertTrue(captured[-1][1].startswith(HASH_A))

    def test_pinned_catalog_merge_reference_rejects_mutation(self):
        """Bug: catalog.py:1736-1756 does not guard against self.ref_hash when merging.

        Live Nessie 2.2.0 confirmed: NessieCatalog(..., ref=b_main, **{'ref.hash': h_c1})
        executed merge_reference(b_feat) with wasApplied=True, mutating b_main at HEAD
        despite the catalog being pinned to an immutable commit hash.
        """
        cat_pin = _make_catalog(ref="main", ref_hash=HASH_A)
        with (
            patch.object(
                cat_pin._client,
                "get_reference",
                return_value=ReferenceInfo(type="BRANCH", name="main", hash=HASH_B),
            ),
            patch.object(
                cat_pin._client,
                "merge_reference",
                return_value={"wasApplied": True, "wasSuccessful": True},
            ),
        ):
            with self.assertRaises(ValueError):
                cat_pin.merge_reference("feature")

    def test_with_ref_preserves_no_ancestor_hash(self):
        """Bug: catalog.py:494-527 omits copying _client.no_ancestor_hash."""
        no_ancestor = "2e1cfa82b035c26cbbbdae632cea070514eb8b773f616aaeaf668e2f0be8f10d"
        cat = _make_catalog(ref="main")
        cat._client.no_ancestor_hash = no_ancestor
        cat._client._compat_checked = True
        clone = cat.with_ref("other")
        self.assertEqual(clone._client.no_ancestor_hash, no_ancestor)

    def test_parse_timeout_ms_rejects_nan_and_inf(self):
        """Bug: catalog.py:194-200 checks only ms <= 0, accepting nan and +inf."""
        for bad in ("nan", float("nan"), "inf", float("inf")):
            with self.subTest(timeout=bad):
                with self.assertRaises(ValueError):
                    _parse_timeout_ms(bad, 5000)

    def test_resolve_uri_and_api_version_preserves_query_string(self):
        """Bug: catalog.py:167-191 appends '/api/v2' after query string on URI."""
        uri, api_version = _resolve_uri_and_api_version("http://host:19120/api/v2?foo=bar", None)
        self.assertEqual(api_version, 2)
        self.assertEqual(uri, "http://host:19120/api/v2?foo=bar")


if __name__ == "__main__":
    unittest.main()
