"""Pre-receive entry point, run from the pinned verifier snapshot. Fails closed.

It reads ref updates from stdin and git objects through plumbing. It never checks out, imports or
executes anything from the pushed commit.

Provenance: new in P06.
"""

from __future__ import annotations

import sys
from pathlib import Path

import callbench


def main(trust_root: str) -> int:
    """Return 0 to accept the push, 1 to refuse it. Provenance: new in P06."""
    try:
        from callbench.release.attest import verify_update
        from callbench.release.trust import TrustStore

        trust = TrustStore(Path(trust_root))
        loaded = Path(callbench.__file__ or "").resolve()
        if not loaded.is_relative_to(trust.root / "verifier"):
            raise RuntimeError("callbench was not loaded from the pinned verifier")
        accepted, message = verify_update(trust, sys.stdin.read().splitlines())
    except Exception as exc:  # any failure of the gate itself refuses the push
        accepted, message = False, f"ERROR: gate could not run ({type(exc).__name__}: {exc})"
    print(f"callbench gate: {'ACCEPT' if accepted else 'REJECT'}: {message}", file=sys.stderr)
    return 0 if accepted else 1
