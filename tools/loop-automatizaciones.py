# Loop de la operadora (automatizaciones): ida y vuelta entre dos puntos donde las manos quedan quietas.
# Entrada: F.npy con los cuadros en gris del video original de Flow (720x1280, 24 fps).
import numpy as np, cv2, os
F=np.load('F.npy').astype(np.float32)
P,Q=10,77                       # quieta al inicio; a mitad del gesto, con las dos manos en los cables
seq=list(range(P,Q+1))+list(range(Q-1,P,-1))
y_a,y_b,x_a,x_b=136,1156,56,656; OW,OH=900,1530
os.makedirs('o',exist_ok=True)
for f in os.listdir('o'): os.remove('o/'+f)
for n,i in enumerate(seq):
    ink=np.clip((240-F[i])/205,0,1)**0.9          # tinta clara sobre negro
    im=cv2.resize((ink[y_a:y_b,x_a:x_b]*255).astype(np.uint8),(OW,OH),interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(f'o/{n:04d}.png',im)
print(len(seq),len(seq)/24)
# ffmpeg -framerate 24 -i o/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 30 -preset veryslow -tune animation -movflags +faststart -an servicio-automatizaciones.mp4
