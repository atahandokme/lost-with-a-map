"""Omission profiles (Section 5.2, Appendix D.1).

A profile describes one missing slot on a turn whose only errors are omissions. It combines the
calibrated slot-presence probability ``p`` with the conditional value margin ``z``: the log
probability of the current value minus that of its strongest non-equivalent competitor, both
scored after ``domain: {domain}; {slot}:``.

The rules are applied in order. These thresholds belong to the diagnostic. They are not the
controller's thresholds: a slot is *active* for a profile at ``p >= .70``, while SAC-P proposes an
addition at ``p > .70`` and a deletion at ``p < .50``.
"""
from __future__ import annotations

ACTIVE, INACTIVE = 0.70, 0.30
# Margin threshold per checkpoint, selected on simulator development goals.
TAU_Z = {"qwen7b": 0.0, "llama8b": 0.0, "mistral7b": 0.0, "olmo7b": 2.5, "olmo32b": 0.0,
         "qwen72b": 0.0, "llama70b": 0.0}
PROFILES = ("Structure", "Ambiguous", "Binding", "Deployment")


def structural_signal(p: float) -> str:
    return "active" if p >= ACTIVE else ("inactive" if p <= INACTIVE else "ambiguous")


def assign(p: float, z, tau_z: float = 0.0) -> str:
    """Profile of one omission. ``z`` may be None when no margin could be computed."""
    signal = structural_signal(p)
    if signal == "inactive":
        return "Structure"
    if signal == "ambiguous" or z is None or abs(z) < tau_z:
        return "Ambiguous"
    if z < -tau_z:
        return "Binding"
    return "Deployment"
