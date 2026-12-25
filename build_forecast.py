"""Fetch NOAA's newest GFS-Wave forecast and turn it into small files for the Forerunner app.

Runs on GitHub a few times a day. Output goes to dist/, which is the finished website.
Source: s3://noaa-gfs-bdp-pds (free, public). Each forecast hour is a GRIB2 file; only the
nine swell fields are downloaded, using the .idx file that lists where each field sits.
"""
import gzip
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
FIELDS = ("SWELL", "SWPER", "SWDIR")  # height, period, direction it comes from
LAST_HOUR = 384  # 16 days
SPOT_STEP = 3  # hours between spot readings
MAP_STEP = 6  # hours between map frames
W, H = 720, 320  # map grid: half degree, 80N to 80S
LAYERS = ("long", "s1", "s2", "s3")
MIN_LONG = 0.5  # metres: ignore smaller swell in the "longest" view


# ---------- download ----------
def get(url, span=None, tries=5):
    for attempt in range(tries):
        try:
            head = {"Range": f"bytes={span[0]}-{span[1]}"} if span else {}
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) or attempt == tries - 1:
                raise
        except (OSError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)


def file_url(run, hour):
    return f"{BUCKET}/gfs.{run:%Y%m%d}/{run:%H}/wave/gridded/gfswave.t{run:%H}z.global.0p25.f{hour:03d}.grib2"


def newest_run(now=None):
    """Newest run whose last hour has been published. Runs start at 00, 06, 12 and 18 UTC."""
    now = now or datetime.now(timezone.utc)
    run = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=now.hour % 6)
    for _ in range(9):
        try:
            get(file_url(run, LAST_HOUR) + ".idx")
            return run
        except urllib.error.HTTPError:
            run -= timedelta(hours=6)
    raise SystemExit("No complete NOAA wave forecast found in the last two days.")


def find_fields(idx):
    """Map (field, swell number) to its byte range. Lines look like
    12:3456789:d=2026122306:SWELL:1 in sequence:24 hour fcst:"""
    rows = [line.split(":") for line in idx.strip().splitlines()]
    out = {}
    for n, row in enumerate(rows):
        name, level = row[3], row[4]
        if name in FIELDS and level[:1] in "123" and "sequence" in level:
            end = int(rows[n + 1][1]) - 1 if n + 1 < len(rows) else ""
            out[name, int(level[0])] = (int(row[1]), end)
    missing = [(f, n) for f in FIELDS for n in (1, 2, 3) if (f, n) not in out]
    if missing:
        raise SystemExit(f"NOAA's file layout has changed. Missing {missing}. Index was:\n{idx}")
    return out


def decode(message):
    """One GRIB2 message to a 721 x 1440 array, 90N first, longitude from 0 east."""
    import eccodes as ec

    h = ec.codes_new_from_message(message)
    try:
        ec.codes_set(h, "missingValue", 9999)
        shape = ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni")
        if shape != (721, 1440):
            raise SystemExit(f"Unexpected NOAA grid {shape}")
        v = ec.codes_get_values(h).reshape(shape).astype(np.float32)
        if ec.codes_get(h, "jScansPositively"):
            v = v[::-1]
        first = ec.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        v = np.roll(v, int(round(first * 4)), 1)
    finally:
        ec.codes_release(h)
    v[v > 9000] = np.nan
    return v


def fetch_hour(run, hour):
    """Three swells x (height, period, direction) x 721 x 1440. NaN where there is no swell."""
    url = file_url(run, hour)
    where = find_fields(get(url + ".idx").decode())
    out = np.empty((3, 3, 721, 1440), np.float32)
    for f, name in enumerate(FIELDS):
        for n in (1, 2, 3):
            out[n - 1, f] = decode(get(url, where[name, n]))
    empty = ~((out[:, 0] > 0) & (out[:, 1] > 1))
    out[np.broadcast_to(empty[:, None], out.shape)] = np.nan
    return out


# ---------- map frames ----------
COL = np.round(((np.arange(W) + 0.5) / 2 - 180) % 360 * 4).astype(int) % 1440
ROW = np.round((90 - (80 - (np.arange(H) + 0.5) / 2)) * 4).astype(int)
SHIFTS = [(i, j) for i in range(-5, 6) for j in range(-5, 6) if i * i + j * j <= 27]


def tidy(height, period, coming_from):
    """Merge small scraps into the swell around them, without averaging different swells.
    Returns three byte planes: period x10 (0 = none), height x20, direction /360*256."""
    pad = 10
    wide = [np.concatenate([a[:, -pad:], a, a[:, :pad]], 1) for a in (height, period, coming_from)]
    h, t, d = wide
    ok = np.isfinite(t)
    if not ok.any():
        return np.zeros((3, H, W), np.uint8)
    dist, (iy, ix) = distance_transform_edt(~ok, return_indices=True)
    h, t, d = h[iy, ix], t[iy, ix], np.radians(d[iy, ix])
    ok = dist <= 2.3  # reach the coast, and close pinholes; real storm gaps stay open
    med = cv2.medianBlur(np.clip(t * 10, 1, 255).astype(np.uint8), 11).astype(np.float32) / 10
    x, y = np.cos(d), np.sin(d)
    weight = np.zeros_like(t)
    total = np.zeros((4, *t.shape), np.float32)
    stack = np.stack([t, h, x, y]).astype(np.float32)
    for i, j in SHIFTS:
        s = np.roll(stack, (i, j), (1, 2))
        w = np.roll(ok, (i, j), (0, 1)) * (np.abs(s[0] - med) < 1.6) * np.float32(np.exp(-(i * i + j * j) / 14))
        weight += w
        total += s * w
    ok &= weight > 0
    t, h, x, y = total / np.maximum(weight, 1e-6)
    # Coarser steps than the eye can see keep the files small
    planes = np.stack([
        np.clip(np.round(t * 5) * 2, 2, 254),
        np.clip(np.round(h * 10) * 2, 0, 254),
        np.round(np.degrees(np.arctan2(y, x)) % 360 / 360 * 64) % 64 * 4,
    ]).astype(np.uint8)
    planes[:, ~ok] = 0
    return planes[:, :, pad:-pad]


def pack(planes):
    """Store each cell as the change from its western neighbour, then gzip."""
    d = planes.copy()
    d[:, :, 1:] = planes[:, :, 1:] - planes[:, :, :-1]
    return gzip.compress(d.tobytes(), 9, mtime=0)


def longest(swells):
    t = np.where(swells[:, 0] >= MIN_LONG, swells[:, 1], -1)
    t = np.nan_to_num(t, nan=-1)
    pick = t.argmax(0)
    out = np.take_along_axis(swells, pick[None, None], 0)[0].copy()
    out[:, t.max(0) < 0] = np.nan
    return out


# ---------- spots ----------
def nearby(spots):
    """For each spot, the sea cells within 1.5 degrees on the side it faces: (rows, cols, distance)."""
    out = []
    for s in spots:
        r0, c0, k = (90 - s["lat"]) * 4, (s["lon"] % 360) * 4, max(0.2, np.cos(np.radians(s["lat"])))
        n = int(6 / k) + 1
        jj, ii = np.mgrid[int(r0) - 7:int(r0) + 8, int(c0) - n:int(c0) + n + 1]
        dx, dy = (ii - c0) * k / 2, (r0 - jj) / 2  # in half degrees
        dist = np.hypot(dx, dy)
        keep = (dist <= 3) & (jj >= 0) & (jj < 721)
        if s.get("face") is not None:
            off = (np.degrees(np.arctan2(dx, dy)) - s["face"] + 180) % 360 - 180
            keep &= (np.abs(off) <= 55) | (dist <= 0.3)
        out.append((jj[keep], ii[keep] % 1440, dist[keep]))
    return out


def choose_cells(readings, cells):
    """Pick the most open cell near each spot: the biggest swell, with a small preference for closer ones."""
    out = []
    for i, (_, _, dist) in enumerate(cells):
        first = np.stack([r[i][0] for r in readings])  # hours x field x cell, main swell
        energy = np.nan_to_num(first[:, 0] * first[:, 1])
        there = np.isfinite(first[:, 1]).mean(0)
        score = energy.sum(0) / np.maximum(1, (energy > 0).sum(0)) * (1 - 0.12 * dist)
        close = there * (dist <= 2.3)
        for allowed in (close >= 0.6, there >= 0.6, close > 0, there > 0):
            if allowed.any():
                out.append(int(np.where(allowed, score, -1).argmax()))
                break
        else:
            out.append(None)
    return out


# ---------- one forecast hour ----------
def work(job):
    run, hour, folder, cells, turn = job
    swells = fetch_hour(run, hour)
    if turn:
        swells[:, 2] = (swells[:, 2] + 180) % 360
    if hour % MAP_STEP == 0:
        small = swells[:, :, ROW][:, :, :, COL]
        for name, layer in zip(LAYERS, (longest(small), *small)):
            with open(f"{folder}/{name}/{hour // MAP_STEP}.bin", "wb") as f:
                f.write(pack(tidy(*layer)))
    return hour, [swells[:, :, r, c] for r, c, _ in cells]


def directions_point_away(first):
    """Swell in the Southern Ocean comes from the west. If it seems to come from the east,
    the file gives the heading instead, so every direction needs turning round."""
    south = first[0][:, 400:600]
    east = np.nansum(np.sin(np.radians(south[2])) * south[0] ** 2) / np.nansum(south[0] ** 2)
    print(f"Direction check: {east:+.2f} (negative means 'coming from', as expected)")
    return east > 0.1


def main(out="dist"):
    began = time.time()
    run = newest_run()
    print(f"Building from the NOAA run of {run:%d %b %Y %H:%M} UTC", flush=True)
    with open("site/spots.json", encoding="utf-8") as f:
        spots = json.load(f)
    cells = nearby(spots)

    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree("site", out)
    name = f"{run:%Y%m%d%H}"
    folder = f"{out}/data/{name}"
    for layer in LAYERS:
        os.makedirs(f"{folder}/{layer}")

    turn = directions_point_away(fetch_hour(run, 0))
    hours = range(0, LAST_HOUR + 1, SPOT_STEP)
    readings = [None] * len(hours)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for hour, r in pool.map(work, [(run, h, folder, cells, turn) for h in hours]):
            readings[hour // SPOT_STEP] = r
            if hour % 48 == 0:
                print(f"  hour {hour} done, {time.time() - began:.0f}s", flush=True)

    # Spot readings: for each spot, three swells of [period x10, height x10, direction] per step
    table = []
    for i, cell in enumerate(choose_cells(readings, cells)):
        if cell is None:
            table.append(None)
            print("No sea data near", spots[i]["name"])
            continue
        v = np.stack([r[i][:, :, cell] for r in readings], 1)  # swell x hour x field
        rows = np.nan_to_num(np.stack([v[..., 1] * 10, v[..., 0] * 10, v[..., 2]], -1)).round().astype(int)
        table.append(rows.reshape(3, -1).tolist())
    with open(f"{folder}/spots.json", "w") as f:
        json.dump(table, f, separators=(",", ":"))
    # Written last: the app reads this first to learn which run to load
    with open(f"{out}/data/latest.json", "w") as f:
        json.dump({"run": f"{run:%Y-%m-%dT%H:%M:%SZ}", "folder": name, "hours": LAST_HOUR,
                   "mapStep": MAP_STEP, "spotStep": SPOT_STEP}, f)
    size = sum(os.path.getsize(os.path.join(d, x)) for d, _, fs in os.walk(out) for x in fs)
    print(f"Finished in {time.time() - began:.0f}s, site is {size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
