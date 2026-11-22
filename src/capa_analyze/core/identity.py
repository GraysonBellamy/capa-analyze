"""Which run a result belongs to.

A run is identified by its ``run_id`` and the digest of its seal file. Two
copies of one run compare equal; a renamed or moved folder is still the same
run. A bundle without a seal has no digest and is identified by ``run_id``
alone, which is weaker and is shown as such.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RunIdentity:
    """Identity of one recorded run.

    Attributes:
        run_id: The ``run_id`` from the manifest.
        seal_digest: SHA-256 of the bytes of ``manifest.sha256``, or None when
            the bundle is not sealed.
    """

    run_id: str
    seal_digest: str | None

    @property
    def sealed(self) -> bool:
        """True when the identity includes a seal digest."""
        return self.seal_digest is not None

    def to_dict(self) -> dict[str, str | None]:
        """Plain form for JSON files."""
        return {"run_id": self.run_id, "seal_digest": self.seal_digest}

    def __str__(self) -> str:
        short = self.seal_digest[:12] if self.seal_digest else "unsealed"
        return f"{self.run_id} ({short})"
