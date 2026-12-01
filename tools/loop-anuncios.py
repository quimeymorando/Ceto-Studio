# Loop del pegador (anuncios). Toma de ChatGPT (imagen) + Google Flow (video).
# El video casi cierra sobre sí mismo: el loop va directo y en los últimos cuadros se acerca al
# comienzo siguiendo el movimiento. El cartel lleva un texto fijo, centrado en el afiche.
# Entrada: F.npy con los cuadros en gris del video original (720x1280, 24 fps) y la fuente Sprat.
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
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
# Texto del cartel. El afiche va de x=278 a x=607 y su borde de arriba cae hacia la izquierda;
# el texto queda centrado entre los dos bordes, a la derecha de los dedos que lo sostienen.
LINES=('META ADS',)
x0,x1,y0=354,530,122; slope=-0.076; SS=4; GAP=8; FONT='Sprat-CondensedBold.otf'
def text_layer(lines):
    im=Image.new('L',(W*SS,H*SS),0); d=ImageDraw.Draw(im)
    bw=(x1-x0)*SS; y=y0*SS
    for t in lines:
        f=ImageFont.truetype(FONT,200); l,tp,r,b=d.textbbox((0,0),t,font=f)
        f=ImageFont.truetype(FONT,int(200*bw/(r-l))); l,tp,r,b=d.textbbox((0,0),t,font=f)
        d.text((x0*SS+(bw-(r-l))/2-l,y-tp),t,font=f,fill=255)
        y+=(b-tp)+GAP*SS
    d.rectangle([x0*SS+bw*0.34,y+3*SS,x0*SS+bw*0.66,y+4.6*SS],fill=255)   # filete
    a=np.asarray(im.resize((W,H),Image.LANCZOS),dtype=np.float32)/255
    xc=(x0+x1)/2
    a=cv2.warpAffine(a,np.float32([[1,0,0],[slope,1,-slope*xc]]),(W,H),flags=cv2.INTER_LINEAR)
    rng=np.random.default_rng(7)                      # grano de tinta impresa
    g=cv2.GaussianBlur(rng.random((H,W)).astype(np.float32),(0,0),1.2); g=(g-g.min())/(g.max()-g.min())
    return cv2.GaussianBlur(a,(0,0),0.45)*(0.86+0.14*g)
T=text_layer(LINES)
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
