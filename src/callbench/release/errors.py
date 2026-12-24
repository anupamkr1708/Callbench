"""Release-layer errors. Each maps to an ERROR outcome (exit 2).

Provenance: new in P06.
"""

from __future__ import annotations

from callbench.errors import CallBenchError


class ReleaseError(CallBenchError):
    """Invalid release input or configuration. Provenance: new in P06."""

    code = "release"


class ManifestError(ReleaseError):
    """A document is malformed, ambiguous or violates its schema. Provenance: new in P06."""

    code = "manifest_invalid"


class TrustError(ReleaseError):
    """The external trust directory is missing or unusable. Provenance: new in P06."""

    code = "trust_invalid"


class SignatureError(TrustError):
    """A required approval signature is missing or does not verify. Provenance: new in P06."""

    code = "signature_invalid"


class GitError(ReleaseError):
    """A read-only git plumbing command failed. Provenance: new in P06."""

    code = "git"
