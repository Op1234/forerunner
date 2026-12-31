"""Fetch NOAA's newest GFS-Wave forecast and turn it into small files for the Forerunner app.

Runs on GitHub a few times a day. Output goes to dist/, which is the finished website.
Source: s3://noaa-gfs-bdp-pds (free, public). Each forecast hour is a GRIB2 file; only the
fifteen fields the app needs are downloaded, using the .idx file that lists where each field sits.
"""
import gzip
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
FIELDS = ("SWELL", "SWPER", "SWDIR")  # height, period, direction it comes from
WIND_WAVES = ("WVHGT", "WVPER", "WVDIR")  # the same three, for waves the wind is still pushing
SEA = ("HTSGW", "WIND", "WDIR")  # height of everything together, wind speed (m/s), where the wind comes from
WANTED = [(f, n) for n in (1, 2, 3) for f in FIELDS] + [(f, 0) for f in WIND_WAVES + SEA]
LAST_HOUR = 384  # 16 days
SPOT_STEP = 3  # hours between spot readings
MAP_STEP = 6  # hours between map frames
W, H = 720, 320  # map grid: half degree, 80N to 80S
LAYERS = ("long", "s1", "s2", "s3", "wind")
# Close-up map: NOAA's full quarter-degree grid, cut into tiles so a phone only fetches the coast it is looking at
CLOSE_W, CLOSE_H = 1440, 640  # points at -180, -179.75 ... and 80, 79.75 ...
TILE_W, TILE_H = 120, 160  # 30 by 40 degrees
TILE_FRAMES = 8  # map frames in each file, plus the first of the next file
MIN_LONG = 0.5  # metres: the "longest" map passes over smaller waves, unless that is all there is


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
    """Map (field, swell number) to its byte range; the number is 0 for surface fields. Lines look like
    12:3456789:d=2026122306:SWELL:1 in sequence:24 hour fcst:"""
    rows = [line.split(":") for line in idx.strip().splitlines()]
    out = {}
    for n, row in enumerate(rows):
        name, level = row[3], row[4]
        key = name, 0 if level == "surface" else int(level[0]) if level[:1] in "123" and "sequence" in level else -1
        if key in WANTED:
            end = int(rows[n + 1][1]) - 1 if n + 1 < len(rows) else ""
            out[key] = (int(row[1]), end)
    missing = [k for k in WANTED if k not in out]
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
    """Two arrays. Waves: (swell 1, 2, 3, wind waves) x (height, period, direction) x 721 x 1440, NaN where
    there are none. Sea: (total height, wind speed, wind direction) x 721 x 1440."""
    url = file_url(run, hour)
    where = find_fields(get(url + ".idx").decode())
    with ThreadPoolExecutor(5) as pool:
        raw = list(pool.map(lambda key: get(url, where[key]), WANTED))
    v = np.stack([decode(m) for m in raw])
    waves, sea = v[:12].reshape(4, 3, 721, 1440), v[12:]
    empty = ~((waves[:, 0] > 0) & (waves[:, 1] > 1))
    waves[np.broadcast_to(empty[:, None], waves.shape)] = np.nan
    return waves, sea


# ---------- map frames ----------
COL = np.round(((np.arange(W) + 0.5) / 2 - 180) % 360 * 4).astype(int) % 1440
ROW = np.round((90 - (80 - (np.arange(H) + 0.5) / 2)) * 4).astype(int)
CLOSE_COL = (np.arange(CLOSE_W) + 720) % 1440
CLOSE_ROW = np.arange(CLOSE_H) + 40


def disc(r2):
    n = int(r2**0.5)
    return [(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1) if i * i + j * j <= r2]


def tidy(height, period, coming_from, windy=None, reach=2.3, blur=11, spread=27):
    """Merge small scraps into the swell around them, without averaging different swells.
    Returns three byte planes: period x10 (0 = none), height x20, direction /360*256. The direction moves in
    steps of 4, which leaves its last bit free to mark wind waves (windy) in the "longest" layer. Distances are in cells."""
    pad = 10
    wide = [np.concatenate([a[:, -pad:], a, a[:, :pad]], 1) for a in (height, period, coming_from)]
    h, t, d = wide
    ok = np.isfinite(t)
    if not ok.any():
        return np.zeros((3, *height.shape), np.uint8)
    dist, (iy, ix) = distance_transform_edt(~ok, return_indices=True)
    h, t, d = h[iy, ix], t[iy, ix], np.radians(d[iy, ix])
    ok = dist <= reach  # reach the coast, and close pinholes; real storm gaps stay open
    med = cv2.medianBlur(np.clip(t * 10, 1, 255).astype(np.uint8), blur).astype(np.float32) / 10
    x, y = np.cos(d), np.sin(d)
    weight = np.zeros_like(t)
    total = np.zeros((4, *t.shape), np.float32)
    stack = np.stack([t, h, x, y]).astype(np.float32)
    for i, j in disc(spread):
        s = np.roll(stack, (i, j), (1, 2))
        w = np.roll(ok, (i, j), (0, 1)) * (np.abs(s[0] - med) < 1.6) * np.float32(np.exp(-(i * i + j * j) / (spread / 1.93)))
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
    if windy is not None:
        w = np.concatenate([windy[:, -pad:], windy, windy[:, :pad]], 1)
        planes[2] += w[iy, ix].astype(np.uint8)
    planes[:, ~ok] = 0
    return planes[:, :, pad:-pad]


def pack(planes):
    """Store each cell as the change from its western neighbour, then gzip."""
    d = planes.copy()
    d[:, :, 1:] = planes[:, :, 1:] - planes[:, :, :-1]
    return gzip.compress(d.tobytes(), 9, mtime=0)


def write_tiles(job):
    """One layer of the close-up map: tile files named tile_part.bin, each frames x 3 x rows x columns."""
    layer, folder, scratch = job
    frames = np.stack([np.load(f"{scratch}/{layer}_{k}.npy") for k in range(LAST_HOUR // MAP_STEP + 1)])
    for part in range((len(frames) - 1) // TILE_FRAMES):
        some = frames[part * TILE_FRAMES:(part + 1) * TILE_FRAMES + 1]
        for n in range(CLOSE_H // TILE_H * (CLOSE_W // TILE_W)):
            r, c = n // (CLOSE_W // TILE_W) * TILE_H, n % (CLOSE_W // TILE_W) * TILE_W
            block = some[:, :, r:r + TILE_H, c:c + TILE_W]
            d = block.copy()
            d[..., 1:] = block[..., 1:] - block[..., :-1]
            with open(f"{folder}/close/{layer}/{n}_{part}.bin", "wb") as f:
                f.write(gzip.compress(d.tobytes(), 6, mtime=0))


def pack_air(speed, coming_from):
    """Wind for the moving streaks, one value a degree: speed east and north in half metres a second, plus 128. 0 = land."""
    row, col = np.round((90 - (80 - (np.arange(160) + 0.5))) * 4).astype(int), (np.arange(360) * 4 + 2 + 720) % 1440
    speed, toward = speed[row][:, col], np.radians(coming_from[row][:, col])
    sea = np.isfinite(speed) & np.isfinite(toward)
    if not sea.any():
        return pack(np.zeros((2, 160, 360), np.uint8))
    dist, (iy, ix) = distance_transform_edt(~sea, return_indices=True)
    speed, toward = speed[iy, ix], toward[iy, ix]  # reach a little way inland, so streaks run up to the coast
    east, north = (np.clip(np.round(-speed * f(toward) * 2) + 128, 1, 255) for f in (np.sin, np.cos))
    return pack((np.stack([east, north]) * (dist <= 2)).astype(np.uint8))


def longest(waves):
    """The longest-period waves at each point, swell or wind waves, and whether they are wind waves."""
    h, t = np.nan_to_num(waves[:, 0]), np.nan_to_num(waves[:, 1])
    # Nothing over the minimum height: take the biggest there is, so calm seas are not left blank
    pick = np.where((h >= MIN_LONG).any(0), np.where(h >= MIN_LONG, t, 0).argmax(0), h.argmax(0))
    return (*np.take_along_axis(waves, pick[None, None], 0)[0], pick == 3)


# ---------- spots ----------
def nearby(spots):
    """For each spot, the sea cells within 1.5 degrees, nearest first: (rows, cols, distance in km).
    Cells on the side away from the open sea count as 55 km further, so they are only a last resort."""
    out = []
    for s in spots:
        r0, c0, k = (90 - s["lat"]) * 4, (s["lon"] % 360) * 4, max(0.2, np.cos(np.radians(s["lat"])))
        n = int(6 / k) + 1
        jj, ii = np.mgrid[int(r0) - 7:int(r0) + 8, int(c0) - n:int(c0) + n + 1]
        dx, dy = (ii - c0) * k * 27.8, (r0 - jj) * 27.8
        dist = np.hypot(dx, dy)
        keep = (dist <= 167) & (jj >= 0) & (jj < 721)
        rank = dist.copy()
        if s.get("face") is not None:
            off = (np.degrees(np.arctan2(dx, dy)) - s["face"] + 180) % 360 - 180
            rank += 55 * (np.abs(off) > 55)
        order = np.argsort(rank[keep], kind="stable")
        out.append((jj[keep][order], ii[keep][order] % 1440, dist[keep][order]))
    return out


def choose_cells(readings, cells):
    """The nearest cell that NOAA treats as sea, on the side the spot faces."""
    out = []
    for i in range(len(cells)):
        there = np.mean([np.isfinite(r[i][1][0]) & (np.nan_to_num(r[i][1][0]) > 0) for r in readings], 0)
        good = np.flatnonzero(there >= 0.6)
        if not good.size:
            good = np.flatnonzero(there > 0)
        out.append(int(good[0]) if good.size else None)
    return out


# ---------- one forecast hour ----------
def work(job):
    run, hour, folder, scratch, cells, turn = job
    waves, sea = fetch_hour(run, hour)
    for part, flip in zip((waves[:3], waves[3:]), turn):
        if flip:
            part[:, 2] = (part[:, 2] + 180) % 360
    if hour % MAP_STEP == 0:
        small = waves[:, :, ROW][:, :, :, COL]
        for name, layer in zip(LAYERS, (longest(small), *small)):
            with open(f"{folder}/{name}/{hour // MAP_STEP}.bin", "wb") as f:
                f.write(pack(tidy(*layer)))
        with open(f"{folder}/air/{hour // MAP_STEP}.bin", "wb") as f:
            f.write(pack_air(sea[1], sea[2]))
        full = waves[:, :, CLOSE_ROW][:, :, :, CLOSE_COL]
        for name, layer in zip(LAYERS[:4], (longest(full), *full[:3])):
            windy = layer[3] if len(layer) > 3 else None
            planes = tidy(*layer[:3], windy, reach=4, blur=5, spread=6)
            np.save(f"{scratch}/{name}_{hour // MAP_STEP}.npy", planes)
    return hour, [(waves[:, :, r, c], sea[:, r, c]) for r, c, _ in cells]


def directions_point_away(first):
    """Swell in the Southern Ocean comes from the west. If it seems to come from the east,
    the file gives the heading instead, so every direction needs turning round. Wind waves
    are checked against the wind itself. Returns whether to turn (swell, wind waves)."""
    waves, sea = first
    south = waves[0][:, 400:600]
    east = np.nansum(np.sin(np.radians(south[2])) * south[0] ** 2) / np.nansum(south[0] ** 2)
    print(f"Direction check: {east:+.2f} (negative means 'coming from', as expected)")
    gap = np.radians(waves[3, 2] - sea[2])
    agree = np.nansum(np.cos(gap) * waves[3, 0] ** 2) / np.nansum(waves[3, 0] ** 2 + 0 * gap)
    print(f"Wind waves against wind: {agree:+.2f} (near +1 means they travel together, as expected)")
    return bool(east > 0.1), bool(agree < 0)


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
    for layer in LAYERS[:4]:
        os.makedirs(f"{folder}/close/{layer}")
    os.makedirs(f"{folder}/air")
    scratch = tempfile.mkdtemp()

    turn = directions_point_away(fetch_hour(run, 0))
    hours = range(0, LAST_HOUR + 1, SPOT_STEP)
    readings = [None] * len(hours)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for hour, r in pool.map(work, [(run, h, folder, scratch, cells, turn) for h in hours]):
            readings[hour // SPOT_STEP] = r
            if hour % 48 == 0:
                print(f"  hour {hour} done, {time.time() - began:.0f}s", flush=True)

    with ProcessPoolExecutor(2) as pool:  # two at a time, to go easy on memory
        list(pool.map(write_tiles, [(layer, folder, scratch) for layer in LAYERS[:4]]))
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"  close-up map done, {time.time() - began:.0f}s", flush=True)

    # Spot readings, one row each for swell 1, 2, 3 and wind waves: [period x10, height x10, direction] per step.
    # The fifth row is the whole sea: [total height x10, wind in knots, where the wind comes from] per step.
    # The sixth is where the reading is taken: [km from the spot, compass direction from the spot].
    table, far = [], []
    for i, cell in enumerate(choose_cells(readings, cells)):
        if cell is None:
            table.append(None)
            print("No sea data near", spots[i]["name"])
            continue
        if cells[i][2][cell] > 50:
            far.append(f"{spots[i]['name']} {cells[i][2][cell]:.0f} km")
        v = np.stack([r[i][0][:, :, cell] for r in readings], 1)  # waves x hour x field
        sea = np.stack([r[i][1][:, cell] for r in readings])  # hour x field
        rows = np.concatenate([np.stack([v[..., 1] * 10, v[..., 0] * 10, v[..., 2]], -1),
                               (sea * [10, 1.94384, 1])[None]])
        row, col, km = (int(a[cell]) if k < 2 else float(a[cell]) for k, a in enumerate(cells[i]))
        dx = ((col / 4 - spots[i]["lon"] + 180) % 360 - 180) * np.cos(np.radians(spots[i]["lat"]))
        toward = np.degrees(np.arctan2(dx, 90 - row / 4 - spots[i]["lat"])) % 360
        table.append(np.nan_to_num(rows).round().astype(int).reshape(5, -1).tolist() + [[round(km), round(toward)]])
    print("Read more than 50 km away:", ", ".join(far) or "none")
    with open(f"{folder}/spots.json", "w") as f:
        json.dump(table, f, separators=(",", ":"))
    # Written last: the app reads this first to learn which run to load
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    with open(f"{out}/data/latest.json", "w") as f:
        json.dump({"run": run.strftime(stamp), "built": datetime.now(timezone.utc).strftime(stamp),
                   "folder": name, "hours": LAST_HOUR, "mapStep": MAP_STEP, "spotStep": SPOT_STEP,
                   "close": True, "air": True}, f)
    size = sum(os.path.getsize(os.path.join(d, x)) for d, _, fs in os.walk(out) for x in fs)
    print(f"Finished in {time.time() - began:.0f}s, site is {size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
