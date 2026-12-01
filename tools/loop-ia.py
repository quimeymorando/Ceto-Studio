# Loop del escribiente (inteligencia artificial).
# Toma de ChatGPT (imagen) + Google Flow (video). En la primera mitad la pluma desaparece y cambia de mano; el tramo limpio va del tintero (cuadro 116) a la escritura (188).
# El loop va y vuelve por ese tramo y frena solo en los extremos. La tinta sale de tinta.py.
# Entrada: F.npy con los cuadros en gris del video original (720x1280, 24 fps).
import numpy as np
from tinta import estable, frac, idavuelta, guardar
F=np.load('F.npy')
A,B=116,188                        # tramo limpio del video
out,back=estable(F,A,B)
ts=idavuelta(len(out),ease=10,speed=1.0,desde_el_final=True)
guardar([frac(out,back,t) for t in ts],'o',(236,1143,10,712),(792,1024))
# ffmpeg -framerate 24 -i o/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 32 -preset veryslow -tune animation -movflags +faststart -an servicio-ia.mp4
