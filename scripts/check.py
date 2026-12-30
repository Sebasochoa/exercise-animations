"""Busca fotogramas inventados que salieron mal y apunta sus tramos en pairs.json.

    python check.py TOOLS REPO OUT      (después de `build.py make`)

1. Ida y vuelta: de dos inventados seguidos debe salir el dibujo que hay entre ambos.
2. Trozos: cada trozo de un inventado debe existir, cerca, en uno de sus dos dibujos. Lo que queda
   medio transparente no existe en ninguno.

En pairs.json, `raw` son los tramos que se quedan solo con los dibujos, y `seen_ok` los que esta
prueba marca pero que a simple vista están bien. Después hay que repetir `build.py join`.
"""

import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from build import STEPS, interpolate, jobs_of

TRIP = 300  # píxeles que pueden cambiar en la ida y vuelta
PEAK = 25  # diferencia de color que se admite en el peor trozo
SCALE, REACH, PATCH = 4, 13, 5
SHIFTS = [
    (x, y)
    for x in range(-REACH, REACH + 1)
    for y in range(-REACH, REACH + 1)
    if x * x + y * y <= REACH * REACH
]


def round_trip(drawing, back):
    """Píxeles del dibujo que no vuelven a salir, sin contar motas sueltas."""
    a, b = (cv2.imread(str(path)).astype(np.int16) for path in (drawing, back))
    changed = (np.abs(a - b).max(2) > 55).astype(np.uint8)
    return int(cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8)).sum())


def small_lab(path):
    image = cv2.imread(str(path)).astype(np.float32) / 255
    image = cv2.resize(image, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)


def worst_patch(before, after, made):
    """Cuánto se aleja el peor trozo de lo más parecido que hay cerca en los dos dibujos."""
    before, after, made = map(small_lab, (before, after, made))
    height, width = made.shape[:2]
    best = np.full((height, width), 1e9, np.float32)
    add_channels = np.ones((1, 3), np.float32)
    for drawing in (before, after):
        padded = cv2.copyMakeBorder(drawing, REACH, REACH, REACH, REACH, cv2.BORDER_REPLICATE)
        for x, y in SHIFTS:
            moved = padded[REACH + y : REACH + y + height, REACH + x : REACH + x + width]
            difference = cv2.transform(cv2.absdiff(made, moved), add_channels)
            best = cv2.min(best, cv2.boxFilter(difference, -1, (PATCH, PATCH)))
    return float(best.max())


def main():
    tools, repo, out = (Path(folder).resolve() for folder in sys.argv[1:4])
    work = out / '_work'
    order = json.loads((work / 'order.json').read_text())
    jobs = [job for job in jobs_of(repo, order) if job.slot is not None]
    pairs = [(job, k) for job in jobs for k in range(job.count - 1)]

    def drawing(job, k):
        return work / 'big' / f'{job.id}.{k}.png'

    def middle(job, k):
        return work / 'fi_out' / f'{(job.slot + k) * STEPS + STEPS // 2 + 1:06d}.png'

    source, target = work / 'check_in', work / 'check_out'
    for folder in (source, target):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
    for n, pair in enumerate(pairs):
        os.link(middle(*pair), source / f'{n:06d}.png')
    interpolate(tools, source, target, 2 * len(pairs))

    def trip(n):
        job, k = pairs[n]
        if k == job.count - 2:
            return 0  # último tramo: no tiene otro detrás
        return round_trip(drawing(job, k + 1), target / f'{2 * n + 2:06d}.png')

    def patch(pair):
        job, k = pair
        return worst_patch(drawing(job, k), drawing(job, k + 1), middle(job, k))

    cv2.setNumThreads(1)
    with ThreadPoolExecutor() as pool:
        trips = list(pool.map(trip, range(len(pairs))))
        patches = list(pool.map(patch, pairs))

    doubtful = set()
    for n, (job, k) in enumerate(pairs):
        # Una ida y vuelta mala puede venir de cualquiera de sus dos tramos.
        worst_trip = max(trips[n], trips[n - 1] if k else 0)
        if worst_trip > TRIP or patches[n] > PEAK:
            doubtful.add(f'{job.id}:{k}')

    file = tools / 'pairs.json'
    known = json.loads(file.read_text()) if file.exists() else {'raw': [], 'seen_ok': []}
    seen_ok = set(known['seen_ok'])
    raw = (set(known['raw']) | doubtful) - seen_ok
    new = raw - set(known['raw'])
    file.write_text(json.dumps({'raw': sorted(raw), 'seen_ok': sorted(seen_ok)}, indent=0))
    print(f'{len(pairs)} tramos, {len(doubtful)} dudosos, {len(new)} nuevos, {len(raw)} en raw')


if __name__ == '__main__':
    main()
