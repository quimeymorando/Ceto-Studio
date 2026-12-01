# Loop de la imprenta (webs y apps).
# Toma de ChatGPT (imagen) + Google Flow (video). Después del primer tirón de la palanca el video se emborrona y cambia las manos; el tramo limpio son los cuadros 2 a 26.
# El loop va y vuelve por ese tramo y frena solo en los extremos. La tinta sale de tinta.py.
# Entrada: F.npy con los cuadros en gris del video original (720x1280, 24 fps).
import numpy as np
from tinta import estable, frac, idavuelta, guardar
F=np.load('F.npy')
A,B=2,26                        # tramo limpio del video
out,back=estable(F,A,B)
ts=idavuelta(len(out),ease=6,speed=0.5,desde_el_final=False)
guardar([frac(out,back,t) for t in ts],'o',(209,1075,8,716),(792,968))
# ffmpeg -framerate 24 -i o/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 32 -preset veryslow -tune animation -movflags +faststart -an servicio-webs.mp4
