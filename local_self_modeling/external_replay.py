"""Verify a frozen external study against audited BLAS reduction profiles.

The original archive is always pinned byte-for-byte. An alternate replay must
match its *entire* pre-audited canonical SHA-256, not merely stay within a
tolerance. Also independently restrict the changed fields and their absolute
errors so a new digest alone cannot authorize a different scientific result.
"""

from hashlib import sha256
from math import isfinite

from .evidence import check_replay
from .validation import canonical_json, read_json


def check_profile_replay(fresh, frozen_raw, label, archive_sha256, replay_sha256, limits):
    """Check exact replay or a declared profile; [] denotes a list index."""
    check_replay(sha256(frozen_raw).hexdigest(), archive_sha256, f"{label} archive SHA-256")
    frozen = read_json(frozen_raw)
    differences = []

    def audit(actual, expected, field, location):
        if type(actual) is dict and type(expected) is dict and actual.keys() == expected.keys():
            for key in expected:
                audit(actual[key], expected[key], f"{field}.{key}" if field else key, f"{location}.{key}")
        elif type(actual) is list and type(expected) is list and len(actual) == len(expected):
            for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
                audit(left, right, f"{field}[]", f"{location}[{index}]")
        elif (type(actual) is float and type(expected) is float and actual != expected
              and field in limits and isfinite(actual) and abs(actual - expected) <= limits[field]):
            differences.append(abs(actual - expected))
        else:
            # Keep the normal strict check and indexed diagnostic for every other value.
            check_replay(actual, expected, location)

    audit(fresh, frozen, "", label)
    digest = sha256(canonical_json(fresh) + b"\n").hexdigest()
    if not differences:
        # Structural equality alone cannot distinguish -0.0 from +0.0.
        check_replay(digest, archive_sha256, f"{label} exact replay SHA-256")
        return
    permitted = replay_sha256 if isinstance(replay_sha256, tuple) else (replay_sha256,)
    check_replay(digest in permitted, True, f"{label} alternate replay SHA-256")
    print(f"{label}: verified alternate BLAS profile {digest}; "
          f"changed rounded floats={len(differences)}, max |delta|={max(differences):.4g}")
