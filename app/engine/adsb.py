"""ADS-B aircraft near the site: fetch, where each one is in the sky, and where
it will be a few seconds from now.

Source: adsb.lol's public "aircraft near a point" feed (readsb JSON). The
query is made with the site's position ROUNDED to 0.1 deg (about 10 km), so
the exact site is never sent; bearing, elevation and range are then worked
out here from the exact site.

Limits to keep in mind:
- A position is 1-10 s old when it arrives. `Aircraft.at()` moves it along
  its reported track and speed, which is good on a straight leg and wrong in
  a turn.
- Heights are taken above mean sea level and the site is assumed to be at
  `site_elev_m` (default 0).
- Not every aircraft transmits ADS-B.
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
from dataclasses import dataclass

R_EARTH_M = 6371000.0
KT_TO_MS = 0.514444
FT_TO_M = 0.3048
FEED_URL = "https://api.adsb.lol/v2/point/{lat:.1f}/{lon:.1f}/{radius_nm:d}"
QUERY_ROUND_DEG = 0.1
USER_AGENT = "pods-skytrack"


def look_angles(site_lat: float, site_lon: float, lat: float, lon: float,
                alt_m: float, site_elev_m: float = 0.0):
    """(bearing deg true, elevation deg, slant range m, ground distance m)
    of a point at lat/lon/alt_m seen from the site. Spherical Earth with
    curvature; no refraction."""
    p1, p2 = math.radians(site_lat), math.radians(lat)
    dl = math.radians(lon - site_lon)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2)
    theta = 2 * math.asin(min(1.0, math.sqrt(a)))            # central angle
    brg = math.degrees(math.atan2(
        math.sin(dl) * math.cos(p2),
        math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))) % 360.0
    r0 = R_EARTH_M + site_elev_m
    r1 = R_EARTH_M + alt_m
    horiz = r1 * math.sin(theta)
    vert = r1 * math.cos(theta) - r0
    elev = math.degrees(math.atan2(vert, horiz)) if (horiz or vert) else 90.0
    return brg, elev, math.hypot(horiz, vert), R_EARTH_M * theta


def advance(lat: float, lon: float, track_deg: float, dist_m: float):
    """lat/lon after flying dist_m along a constant true track."""
    d = dist_m / R_EARTH_M
    t = math.radians(track_deg)
    p1 = math.radians(lat)
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(t))
    l2 = math.radians(lon) + math.atan2(math.sin(t) * math.sin(d) * math.cos(p1),
                                        math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540.0) % 360.0 - 180.0


def direction_to_offset(aim_az: float, aim_alt: float, az: float, alt: float):
    """(dx deg right, dy deg DOWN) of a direction as seen from an aim: the
    inverse of sun_ephem.offset_to_direction."""
    dx = ((az - aim_az + 180.0) % 360.0 - 180.0) * max(0.2, math.cos(math.radians(alt)))
    return dx, aim_alt - alt


@dataclass
class Aircraft:
    hex: str
    flight: str
    reg: str
    type: str
    lat: float
    lon: float
    alt_m: float
    gs_ms: float
    track: float
    vrate_ms: float
    t_pos: float          # time.time() the position was valid

    @property
    def name(self) -> str:
        return self.flight or self.reg or self.hex.upper()

    def at(self, when: float):
        """(lat, lon, alt_m) at time.time() `when`, flown straight from the
        last reported position."""
        dt = max(-5.0, min(120.0, when - self.t_pos))
        lat, lon = advance(self.lat, self.lon, self.track, self.gs_ms * dt)
        return lat, lon, self.alt_m + self.vrate_ms * dt

    def look(self, site, when: float, site_elev_m: float = 0.0):
        """(bearing, elevation, slant range m, ground distance m) from the
        site at time.time() `when`."""
        lat, lon, alt = self.at(when)
        return look_angles(site[0], site[1], lat, lon, alt, site_elev_m)

    def angular_rate(self, site, when: float) -> float:
        """How fast it crosses the sky, deg/s."""
        a0, e0, _r, _d = self.look(site, when)
        a1, e1, _r, _d = self.look(site, when + 1.0)
        dx, dy = direction_to_offset(a0, e0, a1, e1)
        return math.hypot(dx, dy)


def parse(payload: dict, t_recv: float | None = None) -> list:
    """Aircraft with a usable airborne position from a readsb JSON reply."""
    t_recv = time.time() if t_recv is None else t_recv
    out = []
    for a in payload.get("ac") or []:
        try:
            lat, lon = a.get("lat"), a.get("lon")
            alt = a.get("alt_geom")
            if alt is None:
                alt = a.get("alt_baro")
            if lat is None or lon is None or not isinstance(alt, (int, float)):
                continue                      # no position, or "ground"
            seen = float(a.get("seen_pos") or 0.0)
            if seen > 30.0:
                continue
            rate = a.get("geom_rate")
            if rate is None:
                rate = a.get("baro_rate") or 0.0
            out.append(Aircraft(
                hex=str(a.get("hex", "")).strip(),
                flight=str(a.get("flight") or "").strip(),
                reg=str(a.get("r") or "").strip(),
                type=str(a.get("t") or "").strip(),
                lat=float(lat), lon=float(lon), alt_m=float(alt) * FT_TO_M,
                gs_ms=float(a.get("gs") or 0.0) * KT_TO_MS,
                track=float(a.get("track") or 0.0),
                vrate_ms=float(rate) * FT_TO_M / 60.0,
                t_pos=t_recv - seen))
        except (TypeError, ValueError):
            continue
    return out


def query_point(site) -> tuple:
    """The site rounded to QUERY_ROUND_DEG: what is sent to the feed."""
    q = QUERY_ROUND_DEG
    return round(round(site[0] / q) * q, 1), round(round(site[1] / q) * q, 1)


def fetch(site, radius_nm: int = 60, timeout: float = 6.0) -> list:
    """Aircraft within radius_nm of the rounded site. Raises on network or
    format errors."""
    qlat, qlon = query_point(site)
    url = FEED_URL.format(lat=qlat, lon=qlon, radius_nm=int(radius_nm))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8", "replace"))
    return parse(payload, time.time())
