# Tinta estable para los loops de las láminas.
# El video de Flow redibuja el sombreado fino en cada cuadro; calcado cuadro por cuadro, las líneas
# aparecen y desaparecen. Para evitarlo:
#  1. la tinta de cada cuadro se promedia con la de sus vecinos, alineados por flujo óptico: lo que
#     persiste queda nítido y lo que cambia de cuadro a cuadro se vuelve un tono parejo;
#  2. lo que no se mueve sale de la mediana en el tiempo y queda clavado;
#  3. los tiempos intermedios (cuando el loop frena) se hacen desplazando el cuadro más cercano con
#     el flujo, nunca fundiendo dos cuadros (el fundido borra el rayado fino a mitad de camino).
import numpy as np, cv2, math
def lp(f,s): return cv2.GaussianBlur(f,(0,0),s)
def ink_of(f): return np.clip((cv2.GaussianBlur(f,(0,0),6)-f-6)/90,0,1)**0.8
def ell(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
_dis=None
def flow(a,b):
    global _dis
    if _dis is None:
        _dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); _dis.setFinestScale(1)
    return cv2.GaussianBlur(_dis.calc(a,b,None),(0,0),1.5)
_grid={}
def grid(shape):
    if shape not in _grid:
        H,W=shape; _grid[shape]=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    return _grid[shape]
def warp(im,fl,k=1.0,interp=cv2.INTER_LINEAR):
    xx,yy=grid(im.shape[:2]); return cv2.remap(im,xx+k*fl[...,0],yy+k*fl[...,1],interp,borderMode=cv2.BORDER_REPLICATE)
def estable(F,a,b,K=2,pesos=(1,0.9,0.7,0.5),tol=14.0,rapido=3.0,still=10,halo=11):
    """Tinta de los cuadros a..b (lista de float32 0..1) y flujo de cada cuadro hacia el anterior."""
    lo=max(0,a-K); hi=min(len(F)-1,b+K)
    fr={i:F[i].astype(np.float32) for i in range(lo,hi+1)}
    u8={i:np.clip(lp(f,1.2),0,255).astype(np.uint8) for i,f in fr.items()}
    low={i:lp(f,3) for i,f in fr.items()}; ink={i:ink_of(f) for i,f in fr.items()}
    med=np.median(np.stack([fr[i] for i in range(a,b+1,max(1,(b-a)//40))]),axis=0).astype(np.float32)
    medl=lp(med,2.5); inkmed=ink_of(med)
    out=[]; back=[None]
    for t in range(a,b+1):
        acc=ink[t]*pesos[0]; ws=np.full(acc.shape,pesos[0],np.float32)
        for k in range(1,K+1):
            for s in (t-k,t+k):
                if s<lo or s>hi: continue
                fl=flow(u8[t],u8[s])
                if s==t-1 and t>a: back.append(fl)
                # el vecino pesa menos si no coincide el tono o si el movimiento es grande (ahí el
                # alineado falla y promediar emborrona; además lo rápido disimula solo el parpadeo)
                v=np.exp(-(np.abs(warp(low[s],fl)-low[t])/tol)**2-(np.hypot(fl[...,0],fl[...,1])/rapido)**2)*pesos[k]
                acc+=v*warp(ink[s],fl); ws+=v
        o=acc/ws
        # lo quieto, de la mediana; lo que se mueve (y un halo corto alrededor), del cuadro
        d=np.abs(lp(fr[t],2.5)-medl)
        mv=(d>still).astype(np.uint8)
        # cerca de lo que se mueve, si la mediana trae un trazo que este cuadro no tiene (el contorno
        # de donde la figura suele estar), manda el cuadro: si no, queda un fantasma
        fant=((lp(inkmed,2)-lp(ink[t],2))>0.12).astype(np.uint8)&cv2.dilate(mv,ell(61))
        m=cv2.dilate(mv|cv2.morphologyEx(fant,cv2.MORPH_OPEN,ell(3)),ell(halo)); m=cv2.GaussianBlur(m.astype(np.float32),(0,0),3)
        out.append(m*o+(1-m)*inkmed)
    return out,back
def frac(out,back,t):
    i=int(math.floor(t+1e-6)); a=t-i
    if a<0.02: return out[i]
    if a>0.98: return out[i+1]
    b=back[i+1]
    if a<0.5: return warp(out[i],b,a,cv2.INTER_CUBIC)
    return warp(out[i+1],b,-(1-a),cv2.INTER_CUBIC)
def idavuelta(n,ease=10,speed=1.0,desde_el_final=False):
    """Tiempos de ida y vuelta entre 0 y n-1 a velocidad pareja, frenando solo cerca de los extremos."""
    L=n-1
    def half(up):
        ts=[]; x=0.0
        while x<L-1e-6:
            ts.append(x if up else L-x)
            d=min(x,L-x); x+=speed*(1.0 if d>=ease else 0.3+0.7*d/ease)
        return ts
    return half(False)+half(True) if desde_el_final else half(True)+half(False)
def fundir(A,B,w,ua,ub):
    """Paso de A a B (w de 0 a 1) acercando cada uno al otro con el flujo, en vez de fundirlos quietos."""
    fa=flow(ua,ub); fb=flow(ub,ua)
    return (1-w)*warp(A,fb,w,cv2.INTER_CUBIC)+w*warp(B,fa,1-w,cv2.INTER_CUBIC)
def guardar(cuadros,carpeta,recorte,salida):
    import os
    y_a,y_b,x_a,x_b=recorte; os.makedirs(carpeta,exist_ok=True)
    for f in os.listdir(carpeta): os.remove(os.path.join(carpeta,f))
    for n,ink in enumerate(cuadros):
        im=cv2.resize((np.clip(ink[y_a:y_b,x_a:x_b],0,1)*255).astype(np.uint8),salida,interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(os.path.join(carpeta,f'{n:04d}.png'),im)
    print(len(cuadros),'cuadros,',round(len(cuadros)/24,2),'s')
