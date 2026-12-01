# Loop del pegador (anuncios). Toma de ChatGPT (imagen) + Google Flow (video).
# El video casi cierra sobre sí mismo: el loop va directo y en los últimos cuadros se acerca al
# comienzo siguiendo el movimiento. El cartel lleva un título fijo, centrado en el afiche, y los logos de las redes.
# Uso: python3 loop-anuncios.py [anuncie-ads|se-buscan|anuncie|hoy|meta-ads]
# Entrada: F.npy con los cuadros en gris del video original (720x1280, 24 fps) y la fuente Sprat.
import sys, numpy as np, cv2
from afiche import capa, logos, OPC
from tinta import estable, fundir, guardar, lp, ell
F=np.load('F.npy'); H,W=F.shape[1:]
S,N,X=8,172,8                   # inicio, largo del loop, cuadros de cierre
out,_=estable(F,0,S+N-1)
u8=lambda i: np.clip(lp(F[i].astype(np.float32),1.2),0,255).astype(np.uint8)
loop=[]
for i in range(N):
    ink=out[S+i]; g=F[S+i].astype(np.float32)
    if i>=N-X:
        w=(i-(N-X)+1)/(X+1); ink=fundir(ink,out[S+i-N],w,u8(S+i),u8(S+i-N)); g=(1-w)*g+w*F[S+i-N]
    loop.append((ink,g))
# Texto del cartel, compuesto como afiche de época (ver afiche.py). El afiche va de x=278 a x=607 y
# su borde de arriba cae hacia la izquierda; el bloque queda centrado entre los dos bordes, a la
# derecha de los dedos que lo sostienen y por encima de la cabeza del pegador.
# Los logos van en la franja derecha del afiche, que es el único papel limpio que el pegador deja a la vista.
TEXTO=sys.argv[1] if len(sys.argv)>1 else 'anuncie-ads'
slope=-0.076
T,_=capa(OPC[TEXTO],H,W,354,530,117,slope)
T=np.maximum(T,0.9*logos(H,W,556,(296,364,432,500),46))
yy,xx=np.mgrid[0:H,0:W]
inside=((xx>283)&(xx<602)&(yy>116+slope*(xx-279))&(yy<690)).astype(np.uint8)
def occ(f):                      # silueta de lo que tapa el cartel (hombre y cepillo)
    m=(f<125).astype(np.uint8)*inside
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,ell(15))
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    m=np.zeros_like(m); cv2.drawContours(m,[c for c in cs if cv2.contourArea(c)>150],-1,1,-1)
    m=cv2.dilate(m,ell(3))
    return cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)
guardar([np.maximum(ink,0.95*T*(1-np.clip(occ(g),0,1))) for ink,g in loop],'o',(60,1220,51,651),(720,1392))
# ffmpeg -framerate 24 -i o/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 32 -preset veryslow -tune animation -movflags +faststart -an servicio-anuncios.mp4
