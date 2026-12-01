# Loop de la operadora (automatizaciones).
# Toma de ChatGPT (imagen) + Google Flow (video). Los cables aparecen y se reacomodan solos; el tramo limpio es cuando enchufa la clavija, cuadros 76 a 114.
# El loop va y vuelve por ese tramo y frena solo en los extremos. La tinta sale de tinta.py.
# Entrada: F.npy con los cuadros en gris del video original (720x1280, 24 fps).
import numpy as np
from tinta import estable, frac, idavuelta, guardar
F=np.load('F.npy')
A,B=76,114                        # tramo limpio del video
out,back=estable(F,A,B)
ts=idavuelta(len(out),ease=8,speed=0.7,desde_el_final=False)
guardar([frac(out,back,t) for t in ts],'o',(227,1137,40,700),(792,1092))
# ffmpeg -framerate 24 -i o/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 32 -preset veryslow -tune animation -movflags +faststart -an servicio-automatizaciones.mp4
