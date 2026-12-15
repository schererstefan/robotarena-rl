"""Checkpoint / VecNormalize pairing.

Training (``rl/train.py``) saves each checkpoint together with the
VecNormalize statistics that were live when that checkpoint was saved:

- ``model.zip``        -> ``vecnormalize.pkl``
- ``best_roster.zip``  -> ``best_roster_vecnormalize.pkl``
- ``anchor_model.zip`` -> ``anchor_vecnormalize.pkl``

Export and evaluation must use the stats paired with the checkpoint
they were given. Using the generic ``vecnormalize.pkl`` (which belongs
to the final ``model.zip``) for e.g. ``best_roster.zip`` silently
normalizes observations with the wrong statistics, so this module is
the one shared resolver for both ``rl/export_ts.py`` and
``rl/evaluate.py``.

This module is pure (stdlib ``os`` only): no torch / SB3 imports, so it
can be unit-tested without a model.
"""
from __future__ import annotations

import os

GENERIC_VECNORMALIZE = "vecnormalize.pkl"

# Checkpoint stem -> paired VecNormalize filename, for the names
# rl/train.py actually saves. ``anchor_model`` is special: train.py
# copies the stats to ``anchor_vecnormalize.pkl``, not
# ``anchor_model_vecnormalize.pkl``.
_KNOWN_PAIRS = {
    "model": GENERIC_VECNORMALIZE,
    "best_roster": "best_roster_vecnormalize.pkl",
    "anchor_model": "anchor_vecnormalize.pkl",
}


def _stem(model_path: str) -> str:
    """Checkpoint stem: basename without a trailing ``.zip``.

    SB3 accepts a model path with or without the ``.zip`` suffix, so
    both ``best_roster.zip`` and ``best_roster`` give ``best_roster``.
    """
    base = os.path.basename(str(model_path))
    if base.endswith(".zip"):
        base = base[:-len(".zip")]
    return base


def paired_vecnormalize_path(model_path: str) -> str:
    """Path of the VecNormalize file paired with ``model_path``.

    Known stems pair exactly (see module docstring); any other stem
    follows the ``<stem>_vecnormalize.pkl`` convention, e.g.
    ``champion.zip`` -> ``champion_vecnormalize.pkl``.
    """
    directory = os.path.dirname(str(model_path))
    filename = _KNOWN_PAIRS.get(_stem(model_path),
                                 f"{_stem(model_path)}_vecnormalize.pkl")
    return os.path.join(directory, filename)


def resolve_vecnormalize(model_path: str,
                         explicit: str | None = None,
                         allow_missing: bool = False) -> str | None:
    """Resolve which VecNormalize file to use for ``model_path``.

    Semantics:

    - An explicit path wins over pairing. If an explicit path is given
      but does not exist, raise ``FileNotFoundError`` -- always, even
      with ``allow_missing=True``. ``allow_missing`` only covers the
      no-norm-found case below; it never turns an explicit path the
      caller asked for into a silent raw (unnormalized) run.
    - Otherwise the file paired with the checkpoint (see
      :func:`paired_vecnormalize_path`) wins if it exists, even when a
      generic ``vecnormalize.pkl`` also exists next to it.
    - If the paired file is missing for a non-``model`` stem and only
      the generic ``vecnormalize.pkl`` exists, raise
      ``FileNotFoundError`` naming the expected paired path: the
      generic file belongs to ``model.zip`` and must not be used
      silently. Pass it explicitly to override. This also raises with
      ``allow_missing=True`` -- use an explicit path to override.
    - If no norm file is found at all, raise ``FileNotFoundError``
      unless ``allow_missing=True``, in which case return ``None``
      (the caller then runs without observation normalization, on
      purpose).
    """
    if explicit is not None:
        if not os.path.exists(explicit):
            raise FileNotFoundError(
                f"explicit VecNormalize path does not exist: {explicit} "
                f"(pass a valid --vecnormalize path, or omit it to use "
                f"the stats paired with {model_path})"
            )
        return str(explicit)

    paired = paired_vecnormalize_path(model_path)
    if os.path.exists(paired):
        return paired

    directory = os.path.dirname(str(model_path))
    generic = os.path.join(directory, GENERIC_VECNORMALIZE)
    if _stem(model_path) != "model" and os.path.exists(generic):
        raise FileNotFoundError(
            f"paired VecNormalize file not found: {paired} "
            f"(expected next to {model_path}); refusing to use the "
            f"generic {generic}, which belongs to model.zip -- pass "
            f"--vecnormalize explicitly to override"
        )

    if allow_missing:
        return None
    raise FileNotFoundError(
        f"paired VecNormalize file not found: {paired} "
        f"(expected next to {model_path}); pass --vecnormalize "
        f"explicitly, or --allow-missing-vecnormalize to run without "
        f"observation normalization on purpose"
    )
