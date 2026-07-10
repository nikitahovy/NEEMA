"""Typer CLI. Thin plumbing over the tested Gallery/Matcher — no ML logic lives here.

Consent is supplied as `--consent <ref>`; it becomes a stored consent record. The gate itself is
enforced in the gallery layer (Gallery.enroll -> validate_consent), so an empty/missing ref is
refused there, not by special-casing here.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import typer

from faceid.auth import Authenticator, CredentialStore, Principal, get_credential_store
from faceid.authz import Action, Unauthorized, require
from faceid.config import get_settings
from faceid.consent import Consent, ConsentError
from faceid.gallery import EnrollmentError, Gallery
from faceid.match import Matcher
from faceid.store import GalleryStore, get_store

app = typer.Typer(help="faceid — consent-gated, closed-gallery face identification.",
                  no_args_is_help=True)


def _store() -> GalleryStore:
    """Store accessor — monkeypatched in tests to inject an in-memory store."""
    return get_store(get_settings())


def _cred_store() -> CredentialStore:
    """Credential store accessor — monkeypatched in tests."""
    return get_credential_store(get_settings())


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _authenticate() -> Principal:
    """Identify the operator from FACEID_API_KEY. No key / bad key -> the command is refused."""
    principal = Authenticator(_cred_store()).verify(os.getenv("FACEID_API_KEY"))
    if principal is None:
        typer.echo("authentication failed: set FACEID_API_KEY to a valid credential "
                   "(faceid auth bootstrap-admin to create the first one).", err=True)
        raise typer.Exit(2)
    return principal


def _authorize(principal: Principal, action: Action) -> None:
    try:
        require(principal, action)
    except Unauthorized as e:
        typer.echo(f"forbidden: {e}", err=True)
        raise typer.Exit(3)


@app.command()
def info() -> None:
    """Show the active configuration."""
    s = get_settings()
    typer.echo(f"detector backend : {s.detector_backend}")
    typer.echo(f"store / index    : {s.store_backend} / {s.index_backend}")
    typer.echo(f"model pack       : {s.model_pack}  (embed {s.model_pack}/{s.recognition_model})")
    typer.echo(f"match threshold  : {s.match_threshold}")
    typer.echo(f"supabase configured : {bool(s.supabase_db_url)}")


@app.command()
def enroll(
    image_paths: list[str] = typer.Argument(..., help="Reference image paths."),
    name: str = typer.Option(..., "--name", help="Identity name."),
    consent: str = typer.Option(..., "--consent", help="Consent reference (subject). Required."),
    purpose: str = typer.Option("enrollment", "--purpose", help="Consent purpose."),
    expires_days: int | None = typer.Option(None, "--expires-days", help="Consent validity window."),
) -> None:
    """Enroll a consented identity. Refuses (nonzero exit) without a valid consent record."""
    principal = _authenticate()
    _authorize(principal, Action.ENROLL)
    consent_rec = Consent(
        subject_ref=consent, purpose=purpose, granted_at=_utcnow(),
        expires_at=(_utcnow() + timedelta(days=expires_days)) if expires_days else None,
        source="cli",
    )
    gallery = Gallery(store=_store(), settings=get_settings())
    try:
        identity_id = gallery.enroll(name, list(image_paths), consent=consent_rec,
                                     operator=str(principal.principal_id), now=_utcnow())
    except ConsentError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2)
    except EnrollmentError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"enrolled {name!r}  identity_id: {identity_id}")


@app.command()
def match(
    image_path: str = typer.Argument(..., help="Query image path."),
    k: int = typer.Option(5, "--k", help="Top-k candidates to return."),
) -> None:
    """Match a query face against the gallery. `unknown` is a normal outcome."""
    principal = _authenticate()
    _authorize(principal, Action.MATCH)
    matcher = Matcher(store=_store(), settings=get_settings())
    result = matcher.identify(image_path, k=k, operator=str(principal.principal_id))
    if result.decision == "identity":
        typer.echo(f"decision: identity  id: {result.identity_id}  score: {result.score:.4f}")
    else:
        top = f"{result.score:.4f}" if result.score is not None else "n/a"
        typer.echo(f"decision: unknown  (best score: {top})")
    if result.candidates:
        typer.echo("top-k:")
        for c in result.candidates:
            typer.echo(f"  id {c.identity_id}  score {c.score:.4f}")


@app.command("list")
def list_identities() -> None:
    """List enrolled identities with consent status."""
    _authorize(_authenticate(), Action.LIST)
    gallery = Gallery(store=_store(), settings=get_settings())
    rows = gallery.list_identities(now=_utcnow())
    if not rows:
        typer.echo("(no identities enrolled)")
        return
    for i in rows:
        typer.echo(f"id {i.id}  {i.name!r}  consent={i.consent_status}  "
                   f"active={i.active}  embeddings={i.num_embeddings}")


@app.command()
def purge(
    identity_id: int = typer.Argument(..., help="Identity id to fully remove."),
    yes: bool = typer.Option(False, "--yes", help="Skip confirmation."),
) -> None:
    """Right-to-be-forgotten: purge an identity and all traces."""
    principal = _authenticate()
    _authorize(principal, Action.PURGE)
    if not yes:
        typer.confirm(f"Permanently purge identity {identity_id} and all its biometrics?", abort=True)
    gallery = Gallery(store=_store(), settings=get_settings())
    removed = gallery.purge(identity_id, operator=str(principal.principal_id))
    typer.echo(f"purged identity {identity_id}  embeddings_removed={removed}  "
               f"(recorded in audit log)")


@app.command()
def reconcile() -> None:
    """Deactivate every identity whose consent has expired (self-correct the gallery), with audit."""
    principal = _authenticate()
    _authorize(principal, Action.RECONCILE)
    gallery = Gallery(store=_store(), settings=get_settings())
    ids = gallery.reconcile(now=_utcnow(), operator=str(principal.principal_id))
    if ids:
        typer.echo(f"deactivated {len(ids)} expired identities: {ids}")
    else:
        typer.echo("no expired identities to deactivate")


@app.command()
def evaluate() -> None:
    """Sweep threshold, report TAR@FAR / rank-1 (Phase 6). See scripts/calibrate_threshold.py."""
    typer.echo("Use scripts/calibrate_threshold.py for calibration (Phase 4/6).", err=True)
    raise typer.Exit(1)


# --------------------------------------------------------------------- credential management
auth_app = typer.Typer(help="Credential management (admin).", no_args_is_help=True)
app.add_typer(auth_app, name="auth")


@auth_app.command("bootstrap-admin")
def bootstrap_admin() -> None:
    """Create the FIRST admin credential (only works when no admin exists). Prints the key once."""
    raw = Authenticator(_cred_store()).bootstrap_admin()
    if raw is None:
        typer.echo("refused: an admin already exists. Use `faceid auth issue` as that admin.",
                   err=True)
        raise typer.Exit(1)
    typer.echo("admin credential created. Store this key now — it will not be shown again:")
    typer.echo(raw)


@auth_app.command("issue")
def issue(role: str = typer.Option(..., "--role", help="admin | operator | viewer."),
          label: str = typer.Option(None, "--label", help="Human label for the credential.")) -> None:
    """Issue a new credential (admin only). Prints the raw key once."""
    _authorize(_authenticate(), Action.MANAGE_CREDENTIALS)
    try:
        principal, raw = Authenticator(_cred_store()).issue(role, label)
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"issued principal_id={principal.principal_id} role={role}. Key (shown once):")
    typer.echo(raw)


@auth_app.command("revoke")
def revoke(principal_id: int = typer.Argument(..., help="Principal id to revoke.")) -> None:
    """Revoke (deactivate) a credential (admin only)."""
    _authorize(_authenticate(), Action.MANAGE_CREDENTIALS)
    Authenticator(_cred_store()).revoke(principal_id)
    typer.echo(f"revoked principal {principal_id}")


if __name__ == "__main__":
    app()
