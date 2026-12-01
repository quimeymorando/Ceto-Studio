# Texto del afiche del pegador, compuesto como cartel de época (varias líneas de distinto cuerpo,
# filetes), y logos de las redes dibujados en línea blanca. Lo usa loop-anuncios.py.
# Necesita las Sprat en .otf: variable de entorno SPRAT con la carpeta.
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import os
SS=4; D=os.environ.get('SPRAT','../v2/')        # carpeta con las Sprat en .otf
CB=D+'Sprat-CondensedBlack.otf'; CBo=D+'Sprat-CondensedBold.otf'; RG=D+'Sprat-Medium.otf'; BD=D+'Sprat-Bold.otf'
def linea(d,t,font,w,track=0):
    """Mide/dibuja t ajustado al ancho w (px de trabajo). Devuelve (fuente, ancho, alto, bbox-top)."""
    def width(f):
        return sum(d.textlength(c,font=f) for c in t)+track*(len(t)-1)
    f=ImageFont.truetype(font,200); f=ImageFont.truetype(font,max(8,int(200*w/width(f))))
    l,tp,r,b=d.textbbox((0,0),t,font=f)
    return f,width(f),b-tp,tp
def capa(spec,H,W,x0,x1,y0,slope):
    """spec: lista de ('t',texto,fuente,fraccion_de_ancho,tracking) | ('r',fraccion,grosor) | ('rr',) | ('g',px)."""
    im=Image.new('L',(W*SS,H*SS),0); d=ImageDraw.Draw(im); bw=(x1-x0)*SS; xc=(x0+x1)/2*SS; y=y0*SS
    for it in spec:
        if it[0]=='t':
            _,t,font,fr,tr=it; f,w,h,tp=linea(d,t,font,bw*fr,tr*SS)
            x=xc-w/2
            for c in t:
                d.text((x,y-tp),c,font=f,fill=255); x+=d.textlength(c,font=f)+tr*SS
            y+=h
        elif it[0]=='r':
            _,fr,g=it; d.rectangle([xc-bw*fr/2,y,xc+bw*fr/2,y+g*SS],fill=255); y+=g*SS
        elif it[0]=='rr':                       # filete doble: grueso y fino
            d.rectangle([xc-bw/2,y,xc+bw/2,y+2.2*SS],fill=255); d.rectangle([xc-bw/2,y+3.6*SS,xc+bw/2,y+4.3*SS],fill=255); y+=4.3*SS
        elif it[0]=='g': y+=it[1]*SS
    a=np.asarray(im.resize((W,H),Image.LANCZOS),dtype=np.float32)/255
    a=cv2.warpAffine(a,np.float32([[1,0,0],[slope,1,-slope*(x0+x1)/2]]),(W,H),flags=cv2.INTER_LINEAR)
    rng=np.random.default_rng(7)
    g=cv2.GaussianBlur(rng.random((H,W)).astype(np.float32),(0,0),1.2); g=(g-g.min())/(g.max()-g.min())
    return cv2.GaussianBlur(a,(0,0),0.45)*(0.86+0.14*g), y/SS
OPC={
 'se-buscan':[('rr',),('g',7),('t','SE BUSCAN',RG,0.62,3.2),('g',6),('t','CLIENTES',CB,1.0,0),('g',8),('r',1.0,0.8),('g',6),('t','QUE QUIERAN COMPRAR',RG,0.86,1.6),('g',7),('rr',)],
 'anuncie':[('rr',),('g',6),('t','ANUNCIE',CB,1.0,0),('g',6),('t','AQUÍ',CB,0.5,2),('g',7),('r',1.0,0.8),('g',5),('t','Y QUE LO VEA QUIEN COMPRA',RG,0.94,1.0),('g',6),('rr',)],
 'hoy':[('rr',),('g',6),('t','HOY',BD,0.26,4),('g',5),('t','CLIENTES',CB,1.0,0),('g',6),('r',1.0,0.8),('g',5),('t','NUEVOS TODOS LOS DÍAS',RG,0.9,1.4),('g',6),('rr',)],
 'anuncie-ads':[('rr',),('g',7),('t','ANUNCIE AQUÍ',RG,1.0,2.4),('g',7),('t','ADS',CB,0.6,3),('g',9),('rr',)],
 'meta-ads':[('t','META ADS',CBo,1.0,0),('g',11),('r',0.32,1.6)],
}
def logos(H,W,cx,ys,size,slope=0.0,nombres=('instagram','facebook','tiktok','google')):
    """Logos en línea blanca, uno debajo del otro, centrados en x=cx. Dibujo propio simplificado."""
    im=Image.new('L',(W*SS,H*SS),0); d=ImageDraw.Draw(im); u=size*SS/100.0
    for nombre,cy in zip(nombres,ys):
        ox=cx*SS-50*u; oy=cy*SS-50*u
        P=lambda x,y:(ox+x*u,oy+y*u); B=lambda x0,y0,x1,y1:[ox+x0*u,oy+y0*u,ox+x1*u,oy+y1*u]; w=lambda t:max(1,int(round(t*u)))
        if nombre=='instagram':
            d.rounded_rectangle(B(8,8,92,92),radius=24*u,outline=255,width=w(8))
            d.ellipse(B(29,29,71,71),outline=255,width=w(8)); d.ellipse(B(68,21,79,32),fill=255)
        elif nombre=='facebook':
            d.ellipse(B(6,6,94,94),outline=255,width=w(8))
            d.rectangle(B(45,40,57,90),fill=255); d.arc(B(45,22,85,62),180,275,fill=255,width=w(12)); d.rectangle(B(34,48,70,59),fill=255)
        elif nombre=='tiktok':
            d.ellipse(B(18,46,62,90),outline=255,width=w(13)); d.rectangle(B(49,10,62,68),fill=255)
            d.arc(B(62,-16,114,36),88,180,fill=255,width=w(13))
        elif nombre=='google':
            d.arc(B(8,8,92,92),0,312,fill=255,width=w(14)); d.rectangle(B(50,43,92,57),fill=255)
    a=np.asarray(im.resize((W,H),Image.LANCZOS),dtype=np.float32)/255
    rng=np.random.default_rng(11)
    g=cv2.GaussianBlur(rng.random((H,W)).astype(np.float32),(0,0),1.2); g=(g-g.min())/(g.max()-g.min())
    return cv2.GaussianBlur(a,(0,0),0.45)*(0.86+0.14*g)
