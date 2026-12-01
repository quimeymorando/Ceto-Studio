# Loop de la operadora (automatizaciones), toma de ChatGPT (imagen) + Flow (video).
# El video tiene cables que aparecen y se reacomodan solos; el único tramo limpio es cuando enchufa
# la clavija (cuadros 76 a 114). El loop recorre ese tramo en ida y vuelta con una curva suave,
# así frena sola en los dos extremos.
# Entrada: F.npy con los cuadros en gris del video original (720x1280, 24 fps).
import numpy as np, cv2, os, math
F=np.load('F.npy').astype(np.float32)
P,Q,N=76,114,104                 # tramo limpio y largo del loop en cuadros
def at(t):                       # cuadro en un tiempo fraccionario
    i=int(math.floor(t)); a=t-i
    return F[i] if a<1e-3 else (1-a)*F[i]+a*F[i+1]
loop=[at(P+(Q-P)*(1-math.cos(2*math.pi*n/N))/2) for n in range(N)]
# Lo que no se mueve queda fijo (mediana en el tiempo): sin parpadeo del sombreado y archivo más liviano.
med=np.median(np.stack([F[i] for i in range(P,Q+1,2)]),axis=0).astype(np.float32); medb=cv2.GaussianBlur(med,(0,0),2.5)
def steady(f):
    d=np.abs(cv2.GaussianBlur(f,(0,0),2.5)-medb)
    m=cv2.dilate((d>22).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))
    m=cv2.GaussianBlur(m.astype(np.float32),(0,0),5)
    return m*f+(1-m)*med
y_a,y_b,x_a,x_b=227,1137,40,700; OW,OH=792,1092
os.makedirs('o',exist_ok=True)
for f in os.listdir('o'): os.remove('o/'+f)
for n,f in enumerate(loop):
    f=steady(f)
    # solo las líneas (lo más oscuro que su entorno), para que el sombreado denso no quede como un negativo
    ink=np.clip((cv2.GaussianBlur(f,(0,0),6)-f-6)/90,0,1)**0.8
    im=cv2.resize((ink[y_a:y_b,x_a:x_b]*255).astype(np.uint8),(OW,OH),interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(f'o/{n:04d}.png',im)
print(N,N/24)
# ffmpeg -framerate 24 -i o/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 32 -preset veryslow -tune animation -movflags +faststart -an servicio-automatizaciones.mp4
