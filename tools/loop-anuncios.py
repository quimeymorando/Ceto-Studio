# Loop del pegador (anuncios), toma de ChatGPT (imagen) + Flow (video): el video casi cierra solo,
# así que el loop va directo con un fundido corto, y el cartel lleva un texto fijo.
# Entrada: F.npy con los cuadros en gris del video original (720x1280, 24 fps) y la fuente Sprat.
import numpy as np, cv2, os
from PIL import Image, ImageDraw, ImageFont
F=np.load('F.npy').astype(np.float32)
S,N,X=8,172,8                   # inicio, largo del loop, cuadros de fundido
loop=[]
for i in range(N):
    f=F[S+i]
    if i>=N-X:
        w=(i-(N-X)+1)/(X+1); f=(1-w)*f+w*F[S+i-N]
    loop.append(f)
H,W=F.shape[1:]
# Lo que no se mueve queda fijo (mediana en el tiempo): sin el parpadeo del sombreado y con un archivo mucho más liviano.
med=np.median(np.stack(loop[::3]),axis=0).astype(np.float32); medb=cv2.GaussianBlur(med,(0,0),2.5)
def steady(f):
    d=np.abs(cv2.GaussianBlur(f,(0,0),2.5)-medb)
    m=cv2.dilate((d>22).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))
    m=cv2.GaussianBlur(m.astype(np.float32),(0,0),5)
    return m*f+(1-m)*med, m
LINES=('META ADS',)
x0,x1,y0=352,598,122; slope=-0.083; SS=4; GAP=8; FONT='Sprat-CondensedBold.otf'
def text_layer(lines):
    im=Image.new('L',(W*SS,H*SS),0); d=ImageDraw.Draw(im)
    bw=(x1-x0)*SS; y=y0*SS
    for t in lines:
        f=ImageFont.truetype(FONT,200); l,tp,r,b=d.textbbox((0,0),t,font=f)
        f=ImageFont.truetype(FONT,int(200*bw/(r-l))); l,tp,r,b=d.textbbox((0,0),t,font=f)
        d.text((x0*SS+(bw-(r-l))/2-l,y-tp),t,font=f,fill=255)
        y+=(b-tp)+GAP*SS
    d.rectangle([x0*SS+bw*0.34,y+3*SS,x0*SS+bw*0.66,y+4.6*SS],fill=255)   # filete
    print('texto hasta y =',y/SS-GAP)
    a=np.asarray(im.resize((W,H),Image.LANCZOS),dtype=np.float32)/255
    M=np.float32([[1,0,0],[slope,1,-slope*x0]])
    a=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR)
    rng=np.random.default_rng(7)                      # grano de tinta impresa
    g=cv2.GaussianBlur(rng.random((H,W)).astype(np.float32),(0,0),1.2); g=(g-g.min())/(g.max()-g.min())
    return cv2.GaussianBlur(a,(0,0),0.45)*(0.86+0.14*g)
T=text_layer(LINES)
yy,xx=np.mgrid[0:H,0:W]
inside=((xx>283)&(xx<602)&(yy>116+slope*(xx-279))&(yy<690)).astype(np.uint8)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
def occ(f):                      # silueta de lo que tapa el cartel (hombre y cepillo)
    m=(f<125).astype(np.uint8)*inside
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,k)
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    m=np.zeros_like(m); cv2.drawContours(m,[c for c in cs if cv2.contourArea(c)>150],-1,1,-1)
    m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    return cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)
y_a,y_b,x_a,x_b=60,1220,51,651; OW,OH=900,1740
os.makedirs('o',exist_ok=True)
for f in os.listdir('o'): os.remove('o/'+f)
for n,f in enumerate(loop):
    f,mm=steady(f)
    # Esta toma tiene mucho sombreado: invertida tal cual parece un negativo fotográfico.
    # Se queda solo con las líneas (lo más oscuro que su entorno) y el texto se suma después.
    ink=np.clip((cv2.GaussianBlur(f,(0,0),6)-f-6)/90,0,1)**0.8
    ink=np.maximum(ink,0.95*T*(1-np.clip(occ(f),0,1)))
    im=cv2.resize((ink[y_a:y_b,x_a:x_b]*255).astype(np.uint8),(OW,OH),interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(f'o/{n:04d}.png',im)
print(N,N/24)
# ffmpeg -framerate 24 -i o/%04d.png -vf scale=720:1392:flags=lanczos -c:v libx264 -pix_fmt yuv420p -crf 32 -preset veryslow -tune animation -movflags +faststart -an servicio-anuncios.mp4
