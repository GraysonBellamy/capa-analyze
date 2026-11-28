"""Roles: what a channel means, independent of the hardware that recorded it.

Processing asks for ``run.role("mass")``, never for ``"balance.mass"``. A rig
profile maps each role to the channel names that can fill it, in order of
preference. The roles so far are the balance (``mass``), the contact switch
(``contact``), the wall thermocouples (``outer_wall``, ``inner_wall``), the
heater controller's own reading (``heater``), the room sensors
(``ambient_temperature``, ``ambient_humidity``, ``ambient_pressure``) and the
calibration references (``blackbody_temperature``, ``spare_temperature``,
``slug_temperature``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class RigProfile:
    """Role to channel mapping of one apparatus.

    Attributes:
        name: Apparatus name.
        roles: ``{role: (channel, ...)}`` with the preferred channel first.
    """

    name: str
    roles: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def resolve(self, role: str, channels: Iterable[str]) -> str:
        """The channel that fills ``role`` in a run with these channels.

        Raises:
            KeyError: The profile has no such role, or the run has none of its
                channels.
        """
        candidates = self.roles.get(role)
        if candidates is None:
            known = ", ".join(sorted(self.roles))
            raise KeyError(f"{self.name} has no role {role!r} (known roles: {known})")
        present = set(channels)
        for name in candidates:
            if name in present:
                return name
        raise KeyError(
            f"this run recorded none of the channels for role {role!r} ({', '.join(candidates)})"
        )


UMD_CAPA = RigProfile(
    name="UMD CAPA",
    roles=MappingProxyType(
        {
            "mass": ("balance.mass",),
            "contact": ("contact_switch",),
            "outer_wall": ("outer_wall_temperature",),
            "inner_wall": ("inner_wall_temperature",),
            "heater": ("heater.pv",),
            "ambient_temperature": ("ambient.temperature",),
            "ambient_humidity": ("ambient.humidity",),
            "ambient_pressure": ("ambient.pressure",),
            "blackbody_temperature": ("blackbody_temperature",),
            "spare_temperature": ("spare_temperature",),
            "slug_temperature": ("slug_temperature",),
        }
    ),
)
"""The built-in profile for the UMD CAPA rig."""
