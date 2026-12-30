"""Amplía las animaciones de open-exercises-3d y les añade fotogramas.

    python build.py sr   TOOLS REPO OUT [id ...]   amplía los dibujos con la GPU (se puede reanudar)
    python build.py make TOOLS REPO OUT [id ...]   inventa los fotogramas y monta las animaciones
    python build.py join TOOLS REPO OUT [id ...]   vuelve a montarlas sin repetir lo anterior

TOOLS contiene esrgan/, rife/ y pairs.json. REPO es una copia de open-exercises-3d. Sin ids se hacen
todos los ejercicios.
"""

import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIDE = 640  # lado mayor de las animaciones, en píxeles
STEPS = 4  # de un dibujo al siguiente: el propio dibujo y tres fotogramas inventados
HALF = 1050  # duración de la ida, en ms
HOLD = 420  # pausa en cada extremo, en ms
WEBP = dict(quality=70, method=4, kmin=0, kmax=1)
BATCH = 60
WORKERS = 8
LOW_PRIORITY = 0x4000  # BELOW_NORMAL_PRIORITY_CLASS de Windows


@dataclass
class Job:
    id: str
    images: dict
    count: int  # dibujos que tiene
    size: tuple[int, int]
    slot: int | None  # posición de su primer dibujo entre los que se pasan a RIFE


# --- Dibujos originales -------------------------------------------------------------------------


def load(repo):
    """Las imágenes de cada ejercicio, por id."""
    data = json.loads((repo / 'data/exercises.json').read_text('utf8'))
    exercises = {e['id']: e['images'] for e in data['exercises'] if e.get('images')}
    for images in exercises.values():
        if not images.get('between') or images.get('back'):
            continue
        # Algunas animaciones llevan más dibujos que los que vienen sueltos: se sacan de ellas.
        half = Image.open(repo / images['animation']).n_frames // 2
        if half > len(images['between']) + 1:
            images['between'] = [f"{images['animation']}#{k}" for k in range(1, half)]
    return exercises


def drawings(images):
    if images.get('still'):
        return [images['still']]
    middle = images.get('between') or images.get('steps') or []
    return [images['start'], *middle, images['end'], *(images.get('back') or [])]


def full_size(repo, images):
    return Image.open(repo / (images.get('start') or images['still'])).size


def small_size(repo, images):
    """El tamaño de los dibujos intermedios. Los extremos vienen más grandes y se igualan a ellos."""
    if images.get('between'):
        return Image.open(str(repo / images['between'][0]).partition('#')[0]).size
    return tuple(round(side * 0.6) for side in full_size(repo, images))


def open_on_white(path):
    """`ruta#k` es el fotograma k de una animación."""
    name, _, frame = str(path).partition('#')
    image = Image.open(name)
    image.seek(int(frame or 0))
    image = image.convert('RGBA')
    background = Image.new('RGBA', image.size, 'white')
    background.alpha_composite(image)
    return background.convert('RGB')


def jobs_of(repo, ids):
    exercises = load(repo)
    jobs, slot = [], 0
    for id in ids:
        images = exercises[id]
        width, height = full_size(repo, images)
        scale = SIDE / max(width, height)
        size = (round(width * scale), round(height * scale))
        job = Job(id, images, len(drawings(images)), size, None)
        if images.get('between'):
            job.slot = slot
            slot += job.count
        jobs.append(job)
    return jobs


def run(exe, *args):
    done = subprocess.run(
        [str(exe), *map(str, args)],
        capture_output=True,
        text=True,
        cwd=exe.parent,
        creationflags=LOW_PRIORITY,
    )
    if done.returncode:
        raise RuntimeError(done.stderr[-800:])


# --- Paso sr: ampliar -----------------------------------------------------------------------------


def sr(tools, repo, out, ids):
    source, target = out / '_work/sr_in', out / '_work/sr_out'
    for folder in (source, target):
        folder.mkdir(parents=True, exist_ok=True)
    exercises = load(repo)

    def prepare(id):
        size = small_size(repo, exercises[id])
        for k, path in enumerate(drawings(exercises[id])):
            file = source / f'{id}.{k}.png'
            if file.exists():
                continue
            image = open_on_white(repo / path)
            if image.size != size:
                image = image.resize(size, Image.LANCZOS)
            image.save(file)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(prepare, ids))

    # Muchos ejercicios comparten dibujo: cada imagen se amplía una vez y se copia a las iguales.
    twins = {}
    for id in ids:
        for file in sorted(source.glob(f'{id}.*.png')):
            twins.setdefault(hashlib.md5(file.read_bytes()).hexdigest(), []).append(file.name)

    def share(names):
        done = next((name for name in names if (target / name).exists()), None)
        if done is None:
            return False
        for name in names:
            if not (target / name).exists():
                shutil.copyfile(target / done, target / name)
        return True

    todo = [names for names in twins.values() if not share(names)]
    batch_in, batch_out = out / '_work/batch_in', out / '_work/batch_out'
    start = time.time()
    for n in range(0, len(todo), BATCH):
        for folder in (batch_in, batch_out):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir()
        batch = todo[n : n + BATCH]
        for names in batch:
            shutil.copyfile(source / names[0], batch_in / names[0])
        exe = tools / 'esrgan/realesrgan-ncnn-vulkan.exe'
        run(exe, '-i', batch_in, '-o', batch_out, '-n', 'realesrgan-x4plus', '-s', 4, '-g', 0)
        for names in batch:
            shutil.move(batch_out / names[0], target / names[0])
            share(names)
        done = n + len(batch)
        left = (time.time() - start) / done * (len(todo) - done) / 60
        print(f'{done}/{len(todo)} ampliadas, quedan {left:.0f} min', flush=True)


# --- Paso make: tamaño final y fotogramas inventados ----------------------------------------------


def enlarge(small, sharp, size):
    """La ampliación de la IA en los bordes y la clásica en lo liso, donde es más fiel."""
    pixels = np.asarray(small).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    low, high = cv2.erode(pixels, kernel), cv2.dilate(pixels, kernel)
    margin = 6 + 0.15 * (high - low)

    def up(x):
        return cv2.resize(x, size, interpolation=cv2.INTER_LINEAR)

    # Ningún píxel se sale de los colores que tiene alrededor en el original.
    ai = np.asarray(sharp.convert('RGB').resize(size, Image.LANCZOS)).astype(np.float32)
    ai = np.clip(ai, up(low - margin), up(high + margin))
    classic = np.asarray(small.resize(size, Image.LANCZOS)).astype(np.float32)
    edges = np.clip(((high - low).max(2) - 16) / 32, 0, 1)
    weight = up(cv2.GaussianBlur(edges, (3, 3), 0))[..., None]
    return np.clip(ai * weight + classic * (1 - weight), 0, 255).round().astype(np.uint8)


def finish(args):
    """Deja los dibujos de un ejercicio a su tamaño final, con lo que no se mueve igual en todos."""
    work, job = args
    names = [f'{job.id}.{k}.png' for k in range(job.count)]
    small = [Image.open(work / 'sr_in' / name) for name in names]
    large = [enlarge(s, Image.open(work / 'sr_out' / n), job.size) for s, n in zip(small, names)]
    if job.count > 1:
        pixels = [np.asarray(s).astype(np.int16) for s in small]
        spread = np.max(np.stack([np.abs(p - pixels[0]).max(2) for p in pixels]), 0)
        calm = cv2.GaussianBlur(spread.astype(np.float32), (5, 5), 0) < 7
        calm = cv2.erode(calm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        mask = cv2.resize(calm, job.size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)[..., None]
        base = np.median(np.stack(large), 0)
        blended = [np.where(mask > 0.999, base, base * mask + x * (1 - mask)) for x in large]
        large = [np.clip(x, 0, 255).round().astype(np.uint8) for x in blended]
    for name, x in zip(names, large):
        canvas = np.full((SIDE, SIDE, 3), 255, np.uint8)
        canvas[: x.shape[0], : x.shape[1]] = x
        Image.fromarray(canvas).save(work / 'big' / name, compress_level=1)


def make(tools, repo, out, ids):
    work = out / '_work'
    for folder in ('big', 'fi_in', 'fi_out'):
        shutil.rmtree(work / folder, ignore_errors=True)
        (work / folder).mkdir(parents=True)
    # `join` y check.py necesitan saber en qué orden se inventaron los fotogramas.
    (work / 'order.json').write_text(json.dumps(ids))
    jobs = jobs_of(repo, ids)
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(finish, [(work, job) for job in jobs], chunksize=4))

    moving = [job for job in jobs if job.slot is not None]
    for job in moving:
        for k in range(job.count):
            name = f'{job.slot + k:06d}.png'
            shutil.copyfile(work / 'big' / f'{job.id}.{k}.png', work / 'fi_in' / name)
    if moving:
        interpolate(tools, work / 'fi_in', work / 'fi_out', STEPS * sum(j.count for j in moving))
    join(tools, repo, out, ids)


def interpolate(tools, source, target, count):
    exe = tools / 'rife/rife-ncnn-vulkan.exe'
    options = ('-m', 'rife-v4.6', '-n', count, '-g', 0, '-f', '%06d.png')
    run(exe, '-i', source, '-o', target, *options)


# --- Paso join: montar ----------------------------------------------------------------------------


def easing(count):
    """Duración de cada fotograma de la ida, para que el movimiento arranque y frene suave."""
    position = [min(1, max(0, (k - 0.5) / (count - 1))) for k in range(count + 1)]
    edges = [math.acos(1 - 2 * p) / math.pi for p in position]
    return [HALF * (b - a) for a, b in zip(edges, edges[1:])]


def crossfade(real):
    """Poses sueltas: cada una se queda quieta y se funde con la siguiente."""
    tour = real + real[-2:0:-1]
    frames, durations = [], []
    for current, following in zip(tour, tour[1:] + tour[:1]):
        frames += [current] + [Image.blend(current, following, s / 6) for s in range(1, 6)]
        durations += [900] + [40] * 5
    return frames, durations


def movement(work, job, real, raw, read):
    """Los dibujos con sus fotogramas inventados, menos en los tramos de `raw`."""
    cyclic = bool(job.images.get('back'))
    # Con el doble de dibujos basta un fotograma inventado entre cada dos.
    hop = 2 if job.count > 7 and not cyclic else 1
    steps = STEPS // hop
    if cyclic:
        times = [job.images['cycle'] * 1000 / job.count / steps] * (job.count * steps)
    else:
        times = easing((job.count - 1) * steps + 1)
        times[0] = times[-1] = HOLD

    frames, durations, skipped, pending = [], [], 0, 0
    for k in range(job.count if cyclic else job.count - 1):
        own, *between = times[k * steps : (k + 1) * steps]
        frames.append(real[k])
        durations.append(own + pending)
        pending = 0
        # El último dibujo de un ciclo enlaza con el primero, que en RIFE no va detrás.
        if f'{job.id}:{k}' in raw or (cyclic and k == job.count - 1):
            # Sin inventados, los dos dibujos se reparten el tiempo del hueco.
            pending = sum(between) / 2
            durations[-1] += pending
            skipped += 1
        else:
            first = (job.slot + k) * STEPS + 1
            frames += [read(work / 'fi_out' / f'{first + j * hop:06d}.png') for j in range(1, steps)]
            durations += between
    if cyclic:
        durations[0] += pending
        return frames, durations, skipped

    frames.append(real[-1])
    durations.append(times[-1] + pending)
    # La vuelta es la ida al revés. Los extremos salen una vez: su parte del hueco cuenta doble.
    durations[0] += durations[0] - HOLD
    durations[-1] += durations[-1] - HOLD
    return frames + frames[-2:0:-1], durations + durations[-2:0:-1], skipped


def assemble(args):
    out, job, raw = args
    if job.count == 1:
        return None
    work = out / '_work'

    def read(path):
        return Image.open(path).convert('RGB').crop((0, 0, *job.size))

    real = [read(work / 'big' / f'{job.id}.{k}.png') for k in range(job.count)]
    if job.slot is None:
        frames, durations = crossfade(real)
        skipped = 0
    else:
        frames, durations, skipped = movement(work, job, real, raw, read)
    file = out / 'animations' / f'{job.id}.webp'
    frames[0].save(
        file,
        'WEBP',
        save_all=True,
        append_images=frames[1:],
        duration=[max(20, round(d)) for d in durations],
        loop=0,
        **WEBP,
    )
    return file.stat().st_size, skipped


def join(tools, repo, out, ids):
    (out / 'animations').mkdir(exist_ok=True)
    pairs = tools / 'pairs.json'
    raw = set(json.loads(pairs.read_text())['raw']) if pairs.exists() else set()
    order = json.loads((out / '_work/order.json').read_text())
    todo = [(out, job, raw) for job in jobs_of(repo, order) if job.id in ids]
    with ProcessPoolExecutor(WORKERS) as pool:
        done = [result for result in pool.map(assemble, todo, chunksize=2) if result]
    size = sum(size for size, _ in done)
    skipped = sum(skipped for _, skipped in done)
    print(f'{len(done)} animaciones, {size / 1e6:.1f} MB, {skipped} tramos solo con dibujos')


if __name__ == '__main__':
    step, *folders = sys.argv[1:5]
    tools, repo, out = (Path(folder).resolve() for folder in folders)
    ids = sys.argv[5:] or list(load(repo))
    {'sr': sr, 'make': make, 'join': join}[step](tools, repo, out, ids)
