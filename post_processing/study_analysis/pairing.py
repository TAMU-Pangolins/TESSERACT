"""
Which study arms are truly paired.

Two arms are *truly paired* only when, for the same run seed, they draw the
same resonance ladder (energies and J). The ladder is set by the level
density that the generator samples from, so it is shared by arms that differ
only in what they do to the widths:

* cl0 vs cl2 (alpha-cluster states boost theta^2 of existing levels), and
* sf vs emp entrance-width models with the same level density.

Arms with a different level density draw different ladders even from the same
seed (a different rho consumes the random stream differently): ld1 vs ld2,
and the old constant-theta^2 + HFB reference ("ref") vs any new-model arm. A
per-run ratio between such arms gets no variance reduction, so they are
compared as unpaired samples (ratio of medians, independent bootstrap).

Arm names follow the study convention: underscore-separated tokens, one of
which names the level density (``ld1``, ``ld2``, ``hfb``, or ``ref`` for the
reference arm), e.g. ``ld1_cl0``, ``emp_ld2_cl2``, ``ref_cl2``. Anything else
must be given an explicit group with ``overrides``. ``check_pairing.py``
verifies the assumption on the actual RatesMC inputs.
"""

from __future__ import annotations

import re
from typing import Mapping, Optional

_LD_TOKEN = re.compile(r'^(ld\d+|hfb|ref)$')


def ladder_group(arm: str, overrides: Optional[Mapping[str, str]] = None) -> str:
    """Ladder group of an arm: its level-density token, or the override."""
    if overrides and arm in overrides:
        return overrides[arm]
    tokens = [t for t in arm.lower().split('_') if _LD_TOKEN.match(t)]
    if len(tokens) != 1:
        raise ValueError(
            f"Cannot tell which ladder arm {arm!r} uses: expected exactly one of "
            f"ld<N>/hfb/ref in its name, found {tokens or 'none'}. "
            "Give it an explicit ladder group.")
    return tokens[0]


def cluster_setting(arm: str) -> Optional[str]:
    """The cl<N> token of an arm name, or None."""
    tokens = [t for t in arm.lower().split('_') if re.match(r'^cl\d+$', t)]
    return tokens[0] if len(tokens) == 1 else None


def truly_paired(arm_a: str, arm_b: str, overrides: Optional[Mapping[str, str]] = None) -> bool:
    """True if two different arms share ladders for the same seed."""
    return arm_a != arm_b and ladder_group(arm_a, overrides) == ladder_group(arm_b, overrides)


def pairing_label(arm_a: str, arm_b: str, overrides: Optional[Mapping[str, str]] = None) -> str:
    """'paired' or 'unpaired', the label written next to every arm comparison."""
    return 'paired' if truly_paired(arm_a, arm_b, overrides) else 'unpaired'


def parse_overrides(items) -> dict:
    """Parse ``ARM=GROUP`` strings (CLI ``--ladder-group``) into a dict."""
    out = {}
    for item in items or ():
        arm, sep, group = item.partition('=')
        if not sep or not arm or not group:
            raise ValueError(f"Expected ARM=GROUP, got {item!r}.")
        out[arm] = group
    return out
