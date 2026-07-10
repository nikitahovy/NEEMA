"""Role-based authorization — the single enforcement point.

All role->action policy lives here. Callers ask `require(principal, action)`; endpoints and CLI
commands never inline their own role checks (mirrors how the consent gate lives in one layer).
"""

from __future__ import annotations

from enum import Enum


class Action(str, Enum):
    ENROLL = "enroll"
    MATCH = "match"
    LIST = "list"
    PURGE = "purge"
    RECONCILE = "reconcile"
    MANAGE_CREDENTIALS = "manage_credentials"


class Unauthorized(Exception):
    """The principal's role does not permit the requested action (or there is no principal)."""


# The complete policy matrix. admin = every action.
ROLE_ACTIONS: dict[str, set[Action]] = {
    "admin": set(Action),
    "operator": {Action.ENROLL, Action.MATCH, Action.LIST, Action.RECONCILE},
    "viewer": {Action.MATCH, Action.LIST},
}


def can(principal, action: Action) -> bool:
    if principal is None or not getattr(principal, "active", False):
        return False
    return action in ROLE_ACTIONS.get(principal.role, set())


def require(principal, action: Action) -> None:
    """Raise Unauthorized unless `principal`'s role permits `action`."""
    if principal is None:
        raise Unauthorized("no authenticated principal")
    if not can(principal, action):
        raise Unauthorized(f"role {principal.role!r} may not perform {action.value!r}")
