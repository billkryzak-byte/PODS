# -*- coding: utf-8 -*-
"""Where the Sun is, and whether a mount move would pass near it.

Used by SKY TRACK's Sun guard (sky_track_panel.py) once the site's latitude and
longitude are set in Safety Management. Pure maths, no I/O.

Angles in degrees. Azimuth clockwise from true north, altitude above the
horizon. Accuracy of sun_position is about 0.05 deg (NOAA solar calculator
formulas), far finer than the mount's dead-reckoned pointing.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone


def sun_position(lat: float, lon: float, when: "datetime | None" = None):
    """(azimuth, altitude) of the Sun at lat/lon (east positive) at `when`
    (aware datetime; default now, UTC). Includes standard refraction."""
    if when is None:
        when = datetime.now(timezone.utc)
    when = when.astimezone(timezone.utc)
    jd = when.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0
    l0 = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360.0
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    mr = math.radians(m)
    c = (math.sin(mr) * (1.914602 - t * (0.004817 + 0.000014 * t))
         + math.sin(2 * mr) * (0.019993 - 0.000101 * t) + math.sin(3 * mr) * 0.000289)
    true_long = l0 + c
    omega = 125.04 - 1934.136 * t
    app_long = true_long - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    eps0 = 23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0
    eps = math.radians(eps0 + 0.00256 * math.cos(math.radians(omega)))
    decl = math.asin(math.sin(eps) * math.sin(math.radians(app_long)))
    y = math.tan(eps / 2.0) ** 2
    l0r = math.radians(l0)
    eot = 4.0 * math.degrees(
        y * math.sin(2 * l0r) - 2 * e * math.sin(mr) + 4 * e * y * math.sin(mr) * math.cos(2 * l0r)
        - 0.5 * y * y * math.sin(4 * l0r) - 1.25 * e * e * math.sin(2 * mr))      # minutes
    minutes = when.hour * 60.0 + when.minute + (when.second + when.microsecond / 1e6) / 60.0
    tst = (minutes + eot + 4.0 * lon) % 1440.0
    ha = math.radians(tst / 4.0 - 180.0)
    latr = math.radians(lat)
    cz = math.sin(latr) * math.sin(decl) + math.cos(latr) * math.cos(decl) * math.cos(ha)
    cz = max(-1.0, min(1.0, cz))
    zen = math.acos(cz)
    alt = 90.0 - math.degrees(zen)
    den = math.cos(latr) * math.sin(zen)
    if abs(den) < 1e-9:
        az = 180.0
    else:
        a = (math.sin(latr) * cz - math.sin(decl)) / den
        a = math.degrees(math.acos(max(-1.0, min(1.0, a))))
        az = (a + 180.0) % 360.0 if ha > 0 else (540.0 - a) % 360.0
    # refraction (NOAA)
    if alt > 85.0:
        r = 0.0
    else:
        te = math.tan(math.radians(alt))
        if alt > 5.0:
            r = 58.1 / te - 0.07 / te ** 3 + 0.000086 / te ** 5
        elif alt > -0.575:
            r = 1735.0 + alt * (-518.2 + alt * (103.4 + alt * (-12.79 + alt * 0.711)))
        else:
            r = -20.774 / te
        r /= 3600.0
    return az, alt + r


def wrap180(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def separation(az1: float, alt1: float, az2: float, alt2: float) -> float:
    """Great-circle angle between two directions."""
    a1, a2 = math.radians(alt1), math.radians(alt2)
    d = math.radians(az1 - az2)
    c = math.sin(a1) * math.sin(a2) + math.cos(a1) * math.cos(a2) * math.cos(d)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def offset_to_direction(aim_az: float, aim_alt: float, dx: float, dy: float):
    """Direction of something seen dx deg right and dy deg DOWN of the aim
    (as find_sun reports). Tangent-plane, good to a degree inside the WIDE field
    below ~75 deg altitude."""
    alt = max(-89.0, min(89.0, aim_alt - dy))
    az = aim_az + dx / max(0.2, math.cos(math.radians(alt)))
    return az % 360.0, alt


def aim_from_sighting(sun_az: float, sun_alt: float, dx: float, dy: float):
    """Inverse of offset_to_direction: where the aim must be for the Sun to
    appear dx right / dy down of it."""
    aim_alt = sun_alt + dy
    aim_az = sun_az - dx / max(0.2, math.cos(math.radians(sun_alt)))
    return aim_az % 360.0, aim_alt


def closest_approach(path, sun_az: float, sun_alt: float, step: float = 1.0) -> float:
    """Smallest separation from the Sun along a path of (az, alt) corners,
    each leg travelled linearly in az and alt (how the mount moves)."""
    best = 1e9
    for (a0, h0), (a1, h1) in zip(path[:-1], path[1:]):
        da = a1 - a0
        n = max(1, int(max(abs(da), abs(h1 - h0)) / step))
        for i in range(n + 1):
            f = i / n
            best = min(best, separation(a0 + da * f, h0 + (h1 - h0) * f, sun_az, sun_alt))
    return best


def plan_path(start, target, sun_az: float, sun_alt: float, clear: float,
              alt_lo: float = -60.0, alt_hi: float = 85.0):
    """Corners of a move from start to target (each (az, alt), az unwrapped in
    the mount's own continuous frame) that stays `clear` deg from the Sun.
    Tries: azimuth then altitude; altitude then azimuth; then a detour over or
    under the Sun. Returns (path, min_separation) or (None, best_separation)
    when no option clears it (start or target itself too close)."""
    (a0, h0), (a1, h1) = start, target
    options = [[(a0, h0), (a1, h0), (a1, h1)],
               [(a0, h0), (a0, h1), (a1, h1)]]
    for hd in (sun_alt + clear + 5.0, sun_alt - clear - 5.0):
        if alt_lo <= hd <= alt_hi:
            options.append([(a0, h0), (a0, hd), (a1, hd), (a1, h1)])
    best_sep, best = -1.0, None
    for p in options:
        s = closest_approach(p, sun_az, sun_alt)
        if s >= clear:
            return p, s
        if s > best_sep:
            best_sep, best = s, p
    return None, best_sep
