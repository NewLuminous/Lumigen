"""Nessie PyIceberg catalog package."""

import requests

from .auth import NessieAWSSigV4Auth, NessieOAuth2Auth
from .catalog import NessieCatalog
from .client import NessieHttpClient
from .errors import (
    ConflictInfo,
    NessieApiCompatibilityError,
    NessieClientError,
    NessieError,
    NessieReferenceNotFoundError,
)
from .models import ParsedReference, ReferenceInfo, TableReference

__all__ = [
    "ConflictInfo",
    "NessieApiCompatibilityError",
    "NessieAWSSigV4Auth",
    "NessieCatalog",
    "NessieClientError",
    "NessieError",
    "NessieHttpClient",
    "NessieOAuth2Auth",
    "NessieReferenceNotFoundError",
    "ParsedReference",
    "ReferenceInfo",
    "TableReference",
    "requests",
]
