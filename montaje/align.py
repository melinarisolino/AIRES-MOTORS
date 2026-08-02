import cv2, numpy as np, json
base = cv2.imread('../IMAGEN A INTERVENIR .png', cv2.IMREAD_COLOR)
ref  = cv2.imread('../REFERENCIAS.png', cv2.IMREAD_COLOR)
print('base', base.shape, 'ref', ref.shape)

hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
H,S,V = hsv[...,0].astype(int), hsv[...,1].astype(int), hsv[...,2].astype(int)
# annotation strokes are very saturated + bright
anno = ((S>140)&(V>140)).astype(np.uint8)
print('anno px', anno.sum())

# ORB alignment ignoring annotation
mask_ref = ((1-cv2.dilate(anno, np.ones((9,9),np.uint8)))*255).astype(np.uint8)
g1 = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY); g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
orb = cv2.SIFT_create(5000)
k1,d1 = orb.detectAndCompute(g1, None)
k2,d2 = orb.detectAndCompute(g2, mask_ref)
bf = cv2.BFMatcher()
m = bf.knnMatch(d2, d1, k=2)
good=[a for a,b in m if a.distance < 0.75*b.distance]
print('matches', len(good))
src = np.float32([k2[x.queryIdx].pt for x in good]).reshape(-1,1,2)  # ref
dst = np.float32([k1[x.trainIdx].pt for x in good]).reshape(-1,1,2)  # base
M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
print('inliers', int(inl.sum()), 'M=', M)
np.save('M_ref2base.npy', M)
warp = cv2.warpAffine(ref, M, (base.shape[1], base.shape[0]))
cv2.imwrite('ref_aligned.png', warp)
cv2.imwrite('overlay_check.png', cv2.addWeighted(base,0.5,warp,0.5,0))
