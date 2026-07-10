"""Typer CLI. Thin plumbing over the tested Gallery/Matcher — no ML logic lives here.

Consent is supplied as `--consent <ref>`; it becomes a stored consent record. The gate itself is
enforced in the gallery layer (Gallery.enroll -> validate_consent), so an empty/missing ref is
refused there, not by special-casing here.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import typer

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


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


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
    consent_rec = Consent(
        subject_ref=consent, purpose=purpose, granted_at=_utcnow(),
        expires_at=(_utcnow() + timedelta(days=expires_days)) if expires_days else None,
        source="cli",
    )
    gallery = Gallery(store=_store(), settings=get_settings())
    try:
        identity_id = gallery.enroll(name, list(image_paths), consent=consent_rec,
                                     operator="cli", now=_utcnow())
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
    matcher = Matcher(store=_store(), settings=get_settings())
    result = matcher.identify(image_path, k=k, operator="cli")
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
    if not yes:
        typer.confirm(f"Permanently purge identity {identity_id} and all its biometrics?", abort=True)
    gallery = Gallery(store=_store(), settings=get_settings())
    removed = gallery.purge(identity_id, operator="cli")
    typer.echo(f"purged identity {identity_id}  embeddings_removed={removed}  "
               f"(recorded in audit log)")


@app.command()
def reconcile() -> None:
    """Deactivate every identity whose consent has expired (self-correct the gallery), with audit."""
    gallery = Gallery(store=_store(), settings=get_settings())
    ids = gallery.reconcile(now=_utcnow(), operator="cli")
    if ids:
        typer.echo(f"deactivated {len(ids)} expired identities: {ids}")
    else:
        typer.echo("no expired identities to deactivate")


@app.command()
def evaluate() -> None:
    """Sweep threshold, report TAR@FAR / rank-1 (Phase 6). See scripts/calibrate_threshold.py."""
    typer.echo("Use scripts/calibrate_threshold.py for calibration (Phase 4/6).", err=True)
    raise typer.Exit(1)


if __name__ == "__main__":
    app()
