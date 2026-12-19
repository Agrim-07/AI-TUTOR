"""Who is calling the web API. The ONLY place the web channel decides a user id.

DIP/OCP: routes depend on the IdentityResolver abstraction (a FastAPI dependency). The core never sees HTTP
or credentials, only a validated ``user_id`` string, so Phase 2 authentication (Google / Microsoft sign-in
via OAuth 2.0 + OIDC, preferably through Amazon Cognito) is a new resolver class that reads a server-side
session, wired in tutor.app, with no change to the tutor core, repositories or other channels.

Today's resolver is deliberately weak: an anonymous per-browser device id (random, kept in localStorage).
It isolates data between browsers but is NOT authentication: anyone who copies the id can act as that
device. That is acceptable only for a local, single-machine demo bound to 127.0.0.1.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from fastapi import HTTPException, Request

DEVICE_HEADER = "X-Tutor-Device"
DEVICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class IdentityResolver(ABC):
    """Resolve the caller's user id from a request, or reject it."""

    @abstractmethod
    async def __call__(self, request: Request) -> str:
        """Return a validated user id; raise HTTPException(401/422) otherwise."""


class DeviceIdResolver(IdentityResolver):
    """Anonymous device id from a request header (local demo only; see module docstring)."""

    async def __call__(self, request: Request) -> str:
        """Read and validate the device header."""
        device = request.headers.get(DEVICE_HEADER, "")
        if not device:
            raise HTTPException(status_code=401, detail="missing device id")
        if not DEVICE_ID_PATTERN.match(device):
            raise HTTPException(status_code=422, detail="invalid device id")
        return device
