import cv2, numpy as np, json
base = cv2.imread('../IMAGEN A INTERVENIR .png', cv2.IMREAD_COLOR)
ref  = cv2.imread('ref_aligned.png', cv2.IMREAD_COLOR)
h,w = base.shape[:2]
diff = np.abs(ref.astype(int)-base.astype(int)).sum(2)
valid = (diff>110)
hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
Hh,S,V = hsv[...,0].astype(int), hsv[...,1].astype(int), hsv[...,2].astype(int)
valid &= (S>120)&(V>110)
valid[:, :3]=False; valid[:3,:]=False; valid[-18:,:]=False
peaks={'orange':10,'yellow':27,'green':55,'cyan':95,'pink':150}
cols={'orange':(0,120,255),'yellow':(0,255,255),'green':(0,255,0),'cyan':(255,255,0),'pink':(255,0,255)}
vis=base.copy(); out={}
for name,p in peaks.items():
    m = (valid & (np.abs(Hh-p)<=6)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))
    n,lab,stats,cent = cv2.connectedComponentsWithStats(m,8)
    comps=[]
    for i in range(1,n):
        x,y,ww,hh,a = stats[i]
        if a<250: continue
        comps.append(dict(x=int(x),y=int(y),w=int(ww),h=int(hh),area=int(a)))
        cv2.rectangle(vis,(x,y),(x+ww,y+hh),cols[name],2)
    comps.sort(key=lambda c:c['x']); out[name]=comps
    print(name, comps)
json.dump(out, open('zones.json','w'), indent=1)
cv2.imwrite('zones_vis.png', vis)
