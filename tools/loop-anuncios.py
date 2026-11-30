# Loop largo del pegador: ida y vuelta entre dos puntos donde el cepillo queda quieto,
# con un solo cartel fijo.
import numpy as np, cv2, os
from PIL import Image, ImageDraw, ImageFont
F=np.load('F.npy').astype(np.float32)
P,Q=26,160                      # extremos de pasada: el cepillo frena y vuelve
seq=list(range(P,Q+1))+list(range(Q-1,P,-1))
H,W=F.shape[1:]
LINES=('META ADS',)
x0,x1,y0=228,474,216; slope=0.093; SS=4; GAP=8; FONT='Sprat-CondensedBold.otf'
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
inside=((xx>219)&(xx<484)&(yy>186+slope*(xx-214))&(yy<600)).astype(np.uint8)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))
def occ(f):                      # silueta de todo lo que tapa el cartel (hombre y cepillo)
    m=(f<125).astype(np.uint8)*inside
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,k)
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    m=np.zeros_like(m); cv2.drawContours(m,[c for c in cs if cv2.contourArea(c)>150],-1,1,-1)
    m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    return cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)
base={i:F[i]*(1-0.9*T*(1-np.clip(occ(F[i]),0,1))) for i in range(P,Q+1)}
y_a,y_b,x_a,x_b=136,1176,72,648; OW,OH=864,1560
os.makedirs('o4',exist_ok=True)
for f in os.listdir('o4'): os.remove('o4/'+f)
for n,i in enumerate(seq):
    ink=np.clip((240-base[i])/205,0,1)**0.9
    im=cv2.resize((ink[y_a:y_b,x_a:x_b]*255).astype(np.uint8),(OW,OH),interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(f'o4/{n:04d}.png',im)
print(len(seq),len(seq)/24)
