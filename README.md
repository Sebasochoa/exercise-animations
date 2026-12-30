# Animaciones de ejercicios

322 animaciones de gimnasio de [open-exercises-3d](https://github.com/yupipi93/open-exercises-3d) 1.2.0
(commit `2e71b32`), ampliadas de 320 a 640 px y con más fotogramas. Hay máquinas, poleas, Smith, barra,
mancuernas y discos, y de peso corporal solo lo que se hace con aparatos, como dominadas y fondos.

<p>
<img src="images/wger-1801/animation.webp" alt="Sentadilla con barra" width="24%">
<img src="images/wger-158/animation.webp" alt="Jalón al pecho" width="24%">
<img src="images/wger-73/animation.webp" alt="Press de banca con barra" width="24%">
<img src="images/everkinetic-90/animation.webp" alt="Elevaciones laterales con mancuernas" width="24%">
</p>

Cada archivo conserva la ruta que tiene allí, `images/<id>/animation.webp`, y se sirve desde
`https://sebasochoa.github.io/exercise-animations/`.

## Crédito y licencia

[CC BY-SA 4.0](LICENSE), como los originales:

> Exercises: [open-exercises-3d](https://github.com/yupipi93/open-exercises-3d) (CC BY-SA 4.0), from wger,
> Everkinetic and exercises-dataset. Body: Z-Anatomy (Gauthier Kervyn) and BodyParts3D, © The Database
> Center for Life Science.

Cambios respecto a los originales: los dibujos se ampliaron con Real-ESRGAN, RIFE inventó fotogramas
entre los dibujados, el fondo es blanco en vez de transparente y el ritmo es más suave. Los ejercicios,
las posturas y los músculos señalados son los mismos.

Este repositorio no forma parte de open-exercises-3d ni cuenta con su respaldo.

## Cómo se hicieron

En Windows, con Python, `numpy`, `opencv-python` y `pillow`. Hacen falta una copia de open-exercises-3d
(`REPO`) y una carpeta (`TOOLS`) con `scripts/pairs.json`,
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) v0.2.5.0 en `esrgan/` y
[rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) 20221029 en `rife/`.

```
python scripts/build.py sr   TOOLS REPO OUT   # amplía los dibujos
python scripts/build.py make TOOLS REPO OUT   # añade fotogramas y monta las animaciones
python scripts/check.py      TOOLS REPO OUT   # busca fotogramas añadidos que salieron mal
python scripts/build.py join TOOLS REPO OUT   # vuelve a montarlas sin ellos
```

Así se hacen las 514 animaciones del original. `build.py` admite también una lista de ids.
