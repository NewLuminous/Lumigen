"""Unit tests for ``engines.iceberg.catalog.nessie.client``."""

import unittest
from unittest.mock import MagicMock

from pyiceberg.exceptions import BadRequestError

from engines.iceberg.catalog.nessie.client import NessieHttpClient


def _mock_resp(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock(status_code=status_code)
    resp.json.return_value = payload
    resp.reason = ""
    resp.text = str(payload)
    return resp


class TestNessieClient(unittest.TestCase):
    def test_v2_get_reference_detached_does_not_hit_get_all_references(self):
        """Bug: client.py:282-288 calls GET /api/v2/trees/ for 'DETACHED'.

        Live Nessie 2.2.0 returns 200 OK with:
            {'token': None, 'references': [...], 'hasMore': False}
        causing KeyError: 'reference' instead of ValueError.
        """
        session = MagicMock()
        requested_urls: list[str] = []

        def fake_get(url, **kwargs):
            requested_urls.append(url)
            if url.endswith("/config"):
                return _mock_resp(
                    200,
                    {
                        "defaultBranch": "main",
                        "minSupportedApiVersion": 1,
                        "maxSupportedApiVersion": 2,
                        "actualApiVersion": 2,
                        "specVersion": "2.2.0",
                    },
                )
            # Exact Nessie 2.2.0 response for GET /api/v2/trees/
            return _mock_resp(
                200,
                {
                    "token": None,
                    "references": [{"type": "BRANCH", "name": "main", "hash": "1" * 64}],
                    "hasMore": False,
                },
            )

        session.get.side_effect = fake_get
        client = NessieHttpClient("http://localhost:19120/api/v2", api_version=2, session=session)

        with self.assertRaises(ValueError):
            client.get_reference("DETACHED")
        self.assertFalse(
            any(u.rstrip("/").endswith("/trees") for u in requested_urls),
            f"Should not call getAllReferences endpoint; called {requested_urls}",
        )

    def test_v2_create_reference_rejects_or_resolves_relative_source_hash(self):
        """Bug: client.py:302-315 forwards relative commit spec '~1' verbatim.

        Live Nessie 2.2.0 (v2 & v1) rejects hash='~1' with HTTP 400:
        'Target hash must contain a starting commit ID.'
        """
        session = MagicMock()
        posted: list[dict] = []

        def fake_get(url, **kwargs):
            if "/entries" in url:
                return _mock_resp(
                    200,
                    {
                        "effectiveReference": {"type": "BRANCH", "name": "main", "hash": "a" * 64},
                        "entries": [],
                        "hasMore": False,
                    },
                )
            return _mock_resp(
                200,
                {
                    "defaultBranch": "main",
                    "minSupportedApiVersion": 1,
                    "maxSupportedApiVersion": 2,
                    "actualApiVersion": 2,
                    "specVersion": "2.2.0",
                },
            )

        def fake_post(url, json=None, **kwargs):
            posted.append(json)
            if isinstance(json, dict) and json.get("hash") == "~1":
                return _mock_resp(
                    400,
                    {
                        "status": 400,
                        "reason": "Bad Request",
                        "message": "Target hash must contain a starting commit ID.",
                        "errorCode": "BAD_REQUEST",
                    },
                )
            return _mock_resp(200, {"reference": {"type": "BRANCH", "name": "b_new", "hash": "a" * 64}})

        session.get.side_effect = fake_get
        session.post.side_effect = fake_post
        client = NessieHttpClient("http://localhost:19120/api/v2", api_version=2, session=session)

        try:
            info = client.create_reference("b_new", "BRANCH", source_ref_name="main", source_hash="~1")
            self.assertEqual(info.name, "b_new")
            self.assertEqual(posted[-1]["hash"], "a" * 64)
        except BadRequestError as exc:
            self.fail(f"create_reference forwarded unresolved relative hash '~1': {exc}")

    def test_v1_resolve_commit_hash_handles_no_ancestor_hash(self):
        """Bug: client.py:303-315 raises ValueError when v1 /log returns empty logEntries.

        Live Nessie 2.2.0 confirmed: for a 1-commit branch created from
        noAncestorHash, v2 resolves '~1' to noAncestorHash while v1 returns
        empty logEntries and raises ValueError: Could not resolve commit hash.
        """
        no_ancestor = "2e1cfa82b035c26cbbbdae632cea070514eb8b773f616aaeaf668e2f0be8f10d"
        session = MagicMock()

        def fake_get(url, **kwargs):
            if url.endswith("/config"):
                return _mock_resp(
                    200,
                    {"defaultBranch": "main", "maxSupportedApiVersion": 2, "noAncestorHash": no_ancestor},
                )
            return _mock_resp(200, {"token": None, "logEntries": [], "hasMore": False})

        session.get.side_effect = fake_get
        client = NessieHttpClient("http://localhost:19120/api/v1", api_version=1, session=session)
        resolved = client.resolve_commit_hash("single_commit_branch", "~1")
        self.assertEqual(resolved, no_ancestor)

    def test_v1_get_reference_resolves_dash_default_branch(self):
        """Bug: client.py:276-288 forwards literal '-' on API v1.

        Live Nessie 2.2.0 confirmed: GET /api/v1/trees/tree/- returns HTTP 404
        'Named reference - not found' across get_reference, get_commit_log,
        get_diff, get_content, and create_reference.
        """
        session = MagicMock()
        requested_urls: list[str] = []

        def fake_get(url, **kwargs):
            requested_urls.append(url)
            if url.endswith("/config"):
                return _mock_resp(200, {"defaultBranch": "main", "maxSupportedApiVersion": 2})
            if url.endswith("/trees/tree/-"):
                return _mock_resp(
                    404,
                    {
                        "status": 404,
                        "reason": "Not Found",
                        "message": "Named reference '-' not found",
                        "errorCode": "REFERENCE_NOT_FOUND",
                    },
                )
            return _mock_resp(200, {"type": "BRANCH", "name": "main", "hash": "a" * 64})

        session.get.side_effect = fake_get
        client = NessieHttpClient("http://localhost:19120/api/v1", api_version=1, session=session)
        info = client.get_reference("-")
        self.assertEqual(info.name, "main")

    def test_v1_get_diff_respects_prefix_key(self):
        """Bug: client.py:488-506 silently ignores prefix_key on API v1.

        Live Nessie 2.2.0 confirmed: v2 returned 2 diffs for prefix_key=('p1',),
        whereas v1 silently returned all 4 diffs across both 'p1' and 'p2'.
        """
        session = MagicMock()

        def fake_get(url, **kwargs):
            if url.endswith("/config"):
                return _mock_resp(200, {"defaultBranch": "main", "maxSupportedApiVersion": 2})
            return _mock_resp(
                200,
                {
                    "diffs": [
                        {"key": {"elements": ["p1", "t1"]}, "from": None, "to": {"type": "ICEBERG_TABLE"}},
                        {"key": {"elements": ["p2", "t2"]}, "from": None, "to": {"type": "ICEBERG_TABLE"}},
                    ],
                    "hasMore": False,
                },
            )

        session.get.side_effect = fake_get
        client = NessieHttpClient("http://localhost:19120/api/v1", api_version=1, session=session)
        diffs = client.get_diff("b1", "b2", prefix_key=("p1",))
        keys = [tuple(d["key"]["elements"]) for d in diffs]
        self.assertEqual(keys, [("p1", "t1")])

    def test_v1_list_entries_respects_prefix_key(self):
        """Bug: client.py:617-637 silently ignores prefix_key on API v1.

        Live Nessie 2.2.0 confirmed: v2 returned 2 entries for prefix_key=('p1',),
        whereas v1 silently returned all 6 entries across unrelated namespaces.
        """
        session = MagicMock()

        def fake_get(url, **kwargs):
            if url.endswith("/config"):
                return _mock_resp(200, {"defaultBranch": "main", "maxSupportedApiVersion": 2})
            return _mock_resp(
                200,
                {
                    "entries": [
                        {"name": {"elements": ["p1", "t1"]}, "type": "ICEBERG_TABLE"},
                        {"name": {"elements": ["p2", "t2"]}, "type": "ICEBERG_TABLE"},
                    ],
                    "hasMore": False,
                },
            )

        session.get.side_effect = fake_get
        client = NessieHttpClient("http://localhost:19120/api/v1", api_version=1, session=session)
        entries, _ = client.list_entries("b2", prefix_key=("p1",))
        keys = [tuple(e["name"]["elements"]) for e in entries]
        self.assertEqual(keys, [("p1", "t1")])

    def test_merge_reference_resolves_relative_from_hash(self):
        """Bug: client.py:400-442 forwards relative from_hash='~1' verbatim.

        Live Nessie 2.2.0 confirmed HTTP 400 on both v2
        ('Source hash must contain a starting commit ID.') and v1
        ('Hash must consist of the hex representation of 4-32 bytes - but was: ~1').
        """
        session = MagicMock()
        resolved_hash = "b" * 64
        posted: list[dict] = []

        def fake_get(url, **kwargs):
            if url.endswith("/config"):
                return _mock_resp(
                    200,
                    {
                        "defaultBranch": "main",
                        "minSupportedApiVersion": 1,
                        "maxSupportedApiVersion": 2,
                        "actualApiVersion": 2,
                        "specVersion": "2.2.0",
                    },
                )
            return _mock_resp(
                200,
                {
                    "effectiveReference": {"type": "BRANCH", "name": "feature", "hash": resolved_hash},
                    "entries": [],
                    "hasMore": False,
                },
            )

        def fake_post(url, json=None, **kwargs):
            posted.append(json)
            if isinstance(json, dict) and json.get("fromHash") == "~1":
                return _mock_resp(
                    400,
                    {
                        "status": 400,
                        "reason": "Bad Request",
                        "message": "Source hash must contain a starting commit ID.",
                        "errorCode": "BAD_REQUEST",
                    },
                )
            return _mock_resp(200, {"wasApplied": True, "wasSuccessful": True})

        session.get.side_effect = fake_get
        session.post.side_effect = fake_post
        client = NessieHttpClient("http://localhost:19120/api/v2", api_version=2, session=session)
        res = client.merge_reference("main", "a" * 64, "feature", "~1")
        self.assertTrue(res["wasApplied"])
        self.assertEqual(posted[-1]["fromHash"], resolved_hash)

    def test_v2_missing_spec_version_defaults_to_legacy_key_encoding(self):
        """Bug: client.py:90, 165-169 keeps is_spec_2_2_plus=True when specVersion is omitted.

        Mirrors HttpApiV2.java:53, 88-92: older Nessie v2 servers (spec 2.0/2.1) that
        omit specVersion require legacy toPathString() encoding, not 2.2.0 escaping.
        """
        session = MagicMock()
        session.get.return_value = _mock_resp(
            200,
            {
                "defaultBranch": "main",
                "minSupportedApiVersion": 1,
                "maxSupportedApiVersion": 2,
                "actualApiVersion": 2,
            },
        )
        client = NessieHttpClient("http://localhost:19120/api/v2", api_version=2, session=session)
        client.ensure_compatible()
        self.assertFalse(client.is_spec_2_2_plus)
        self.assertEqual(client.encode_key(("ns", "a.b")), "ns.a\x1db")

    def test_v2_create_reference_and_merge_resolve_dash_default_branch(self):
        """Bug: client.py:404-407, 471-505 send literal '-' to POST /trees and /history/merge.

        Live Nessie 2.2.0 confirmed HTTP 404 NessieReferenceNotFoundError:
        "Named reference '-' not found" for create_branch(source_ref='-~1') and
        merge_reference('-~1', dry_run=True) on API v2.
        """
        session = MagicMock()

        def fake_get(url, **kwargs):
            if url.endswith("/config"):
                return _mock_resp(
                    200,
                    {
                        "defaultBranch": "main",
                        "minSupportedApiVersion": 1,
                        "maxSupportedApiVersion": 2,
                        "actualApiVersion": 2,
                        "specVersion": "2.2.0",
                    },
                )
            return _mock_resp(
                200,
                {
                    "effectiveReference": {"type": "BRANCH", "name": "main", "hash": "a" * 64},
                    "entries": [],
                    "hasMore": False,
                },
            )

        def fake_post(url, json=None, **kwargs):
            if isinstance(json, dict) and (json.get("name") == "-" or json.get("fromRefName") == "-"):
                return _mock_resp(
                    404,
                    {
                        "status": 404,
                        "reason": "Not Found",
                        "message": "Named reference '-' not found",
                        "errorCode": "REFERENCE_NOT_FOUND",
                    },
                )
            if "/history/merge" in url:
                return _mock_resp(200, {"wasApplied": False, "wasSuccessful": True})
            return _mock_resp(200, {"reference": {"type": "BRANCH", "name": "b_new", "hash": "a" * 64}})

        session.get.side_effect = fake_get
        session.post.side_effect = fake_post
        client = NessieHttpClient("http://localhost:19120/api/v2", api_version=2, session=session)

        info = client.create_reference("b_new", "BRANCH", source_ref_name="-", source_hash="~1")
        self.assertEqual(info.name, "b_new")
        res = client.merge_reference("target", "b" * 64, "-", "~1", dry_run=True)
        self.assertTrue(res["wasSuccessful"])

    def test_v2_get_commit_log_and_diff_accept_slash_branch_with_at_hash(self):
        """Bug: client.py:514, 558 + models.py:280-296 double-append '@' for 'feature/p2@<hash>'.

        Live Nessie 2.2.0 confirmed HTTP 400 BadRequestError on both
        get_commit_log('feature/p2@<hash>') and get_diff('feature/p2@<hash>', 'feature/p2').
        """
        hash_1 = "a" * 64
        session = MagicMock()
        requested_urls: list[str] = []

        def fake_get(url, **kwargs):
            requested_urls.append(url)
            if url.endswith("/config"):
                return _mock_resp(
                    200,
                    {
                        "defaultBranch": "main",
                        "minSupportedApiVersion": 1,
                        "maxSupportedApiVersion": 2,
                        "actualApiVersion": 2,
                        "specVersion": "2.2.0",
                    },
                )
            if f"%40{hash_1}%40" in url or f"@{hash_1}@" in url:
                return _mock_resp(
                    400,
                    {
                        "status": 400,
                        "reason": "Bad Request",
                        "message": "Reference name must match REF_NAME_PATH_REGEX",
                        "errorCode": "BAD_REQUEST",
                    },
                )
            if "/diff/" in url:
                return _mock_resp(200, {"diffs": [], "hasMore": False})
            return _mock_resp(200, {"logEntries": [], "hasMore": False})

        session.get.side_effect = fake_get
        client = NessieHttpClient("http://localhost:19120/api/v2", api_version=2, session=session)

        client.get_commit_log(f"feature/p2@{hash_1}")
        client.get_diff(f"feature/p2@{hash_1}", "feature/p2")

    def test_v1_get_commit_log_and_diff_accept_at_hash_and_relative_specs(self):
        """Bug: client.py:517-518, 560-569 forward raw '@hash'/'~1' on API v1.

        Live Nessie 2.2.0 confirmed HTTP 400 BadRequestError on v1 get_commit_log
        for 'b_main~1', 'b_main@<hash>', 'feature/p2@<hash>' and HTTP 404
        NessieReferenceNotFoundError on v1 get_diff for 'b_main~1', 'b_main@<hash>',
        '@<hash>', and 'feature/p2@<hash>'.
        """
        hash_1 = "a" * 64
        session = MagicMock()

        def fake_get(url, params=None, **kwargs):
            if url.endswith("/config"):
                return _mock_resp(
                    200,
                    {"defaultBranch": "main", "maxSupportedApiVersion": 2, "actualApiVersion": 1},
                )
            if "/log" in url:
                if "~" in url or "%40" in url or "@" in url:
                    return _mock_resp(
                        400,
                        {
                            "status": 400,
                            "reason": "Bad Request",
                            "message": "getCommitLog.ref: invalid reference name",
                            "errorCode": "BAD_REQUEST",
                        },
                    )
                return _mock_resp(200, {"logEntries": [], "hasMore": False})
            if "/diffs/" in url:
                # RestV1DiffClient.java encodes hashOnRef after '*' in /diffs/{fromRef}*{fromHash}...{toRef}
                if "%40" in url or "@" in url or ("~" in url and "*~" not in url):
                    return _mock_resp(
                        404,
                        {
                            "status": 404,
                            "reason": "Not Found",
                            "message": "Named reference not found",
                            "errorCode": "REFERENCE_NOT_FOUND",
                        },
                    )
                return _mock_resp(200, {"diffs": [], "hasMore": False})
            return _mock_resp(200, {"logEntries": [], "hasMore": False})

        session.get.side_effect = fake_get
        client = NessieHttpClient("http://localhost:19120/api/v1", api_version=1, session=session)

        client.get_commit_log(f"b_main@{hash_1}")
        client.get_commit_log("b_main~1")
        client.get_diff(f"b_main@{hash_1}", "b_main")
        client.get_diff("b_main~1", "b_main")
        client.get_diff(f"@{hash_1}", "b_main")


if __name__ == "__main__":
    unittest.main()
