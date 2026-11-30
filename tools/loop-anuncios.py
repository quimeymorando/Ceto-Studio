import numpy as np, cv2, subprocess, os, sys
from PIL import Image, ImageDraw, ImageFont
F=np.load('F.npy').astype(np.float32)
S,N,X=6,73,6            # inicio, largo del loop, cuadros de fundido
loop=[]
for i in range(N):
    f=F[S+i]
    if i>=N-X:
        w=(i-(N-X)+1)/(X+1); f=(1-w)*f+w*F[S+i-N]
    loop.append(f)
loop=np.stack(loop)
H,W=loop.shape[1:]
plate=np.percentile(loop,92,axis=0)
# --- texto del cartel ---
TEXTS=[('¿CUÁNTO','INVERTISTE?'),('¿CUÁNTOS','ESCRIBIERON?'),('¿CUÁNTOS','COMPRARON?')]
x0,x1,y0=224,478,208; slope=0.093; SS=4
def text_layer(lines):
    im=Image.new('L',(W*SS,H*SS),0); d=ImageDraw.Draw(im)
    bw=(x1-x0)*SS
    y=y0*SS
    for k,t in enumerate(lines):
        size=200
        f=ImageFont.truetype('Sprat-CondensedBold.otf',size)
        l,tp,r,b=d.textbbox((0,0),t,font=f)
        size=int(size*bw/(r-l)); size=min(size,int(46*SS))
        f=ImageFont.truetype('Sprat-CondensedBold.otf',size)
        l,tp,r,b=d.textbbox((0,0),t,font=f)
        d.text((x0*SS+(bw-(r-l))/2-l,y-tp),t,font=f,fill=255)
        y+=(b-tp)+int(9*SS)
    # filete debajo
    d.rectangle([x0*SS+bw*0.3,y+2*SS,x0*SS+bw*0.7,y+3.2*SS],fill=255)
    a=np.asarray(im.resize((W,H),Image.LANCZOS),dtype=np.float32)/255
    M=np.float32([[1,0,0],[slope,1,-slope*x0]])
    return cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR)
TL=[text_layer(t) for t in TEXTS]
band=(slice(195,330),slice(210,490))
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(51,51))
yy,xx=np.mgrid[0:H,0:W]
inside=((xx>219)&(xx<484)&(yy>186+slope*(xx-214))&(yy<600)).astype(np.uint8)
def occ(f):
    m=((plate-f)>95).astype(np.uint8)*inside
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,k)
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    m=np.zeros_like(m); cv2.drawContours(m,[c for c in cs if cv2.contourArea(c)>150],-1,1,-1)
    m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    return cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)
occs=[occ(f) for f in loop]
# borde del barrido: extremo izquierdo de lo que se mueve en la banda del texto
left=[]
for m in occs:
    cs=(m[200:300,236:486]>0.5).sum(axis=0)
    cols=np.where(cs>=12)[0]
    left.append(236+cols.min() if len(cols) else 490)
left=np.array(left,float); print('left',left.astype(int))
cv2.imwrite('occ12.png',(np.clip(occs[12],0,1)*255).astype(np.uint8)[100:600,150:560]); cv2.imwrite('occ0.png',(np.clip(occs[0],0,1)*255).astype(np.uint8)[100:600,150:560])
A,B=0,22
bound=np.full(N,float(x0-10))
run=490.
for i in range(N):
    if i<=B: run=min(run,left[i]+14); bound[i]=run
    if B<i<=B+5: bound[i]=run+(x0-10-run)*(i-B)/5
bound[:A]=490
xs=np.arange(W)[None,:]
out=[]
for n in range(3):
    new,old=TL[n],TL[n-1]
    for i in range(N):
        wipe=np.clip((xs-bound[i])/10,0,1)     # 1 = texto nuevo
        t=old*(1-wipe)+new*wipe
        t=t*(1-np.clip(occs[i],0,1))
        f=loop[i]*(1-0.88*t)
        out.append(f)
out=np.stack(out)
# --- tinta clara sobre negro ---
ink=np.clip((240-out)/205,0,1)**0.9
y_a,y_b,x_a,x_b=136,1176,72,648
ink=ink[:,y_a:y_b,x_a:x_b]
os.makedirs('o',exist_ok=True)
for f in os.listdir('o'): os.remove('o/'+f)
OW,OH=864,1560
for i,fr in enumerate(ink):
    im=cv2.resize((fr*255).astype(np.uint8),(OW,OH),interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(f'o/{i:04d}.png',im)
print(len(ink))
