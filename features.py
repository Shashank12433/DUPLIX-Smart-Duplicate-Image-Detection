import cv2,numpy as np,hashlib
from PIL import Image,ImageOps
from io import BytesIO
cv2.setNumThreads(1)
def describe(raw):
 im=ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert('RGB'); im.thumbnail((400,400)); rgb=np.array(im); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); small=cv2.resize(gray,(64,64)).astype('float32')/255; h=cv2.dct(small)[:8,:8].ravel()[1:]; h=h>np.median(h); kp,d=cv2.SIFT_create(nfeatures=150).detectAndCompute(gray,None)
 return h,small,np.array([k.pt for k in kp],dtype=np.float32),d,hashlib.sha256(raw).hexdigest()
def match(a,b):
 p,d=a[2:4]; q,e=b[2:4]
 if d is None or e is None or min(len(d),len(e))<4:return 0.,0.
 good=[m for z in cv2.BFMatcher().knnMatch(d,e,k=2) if len(z)==2 for m,n in [z] if m.distance<.75*n.distance]
 if len(good)<4:return 0.,0.
 _,mask=cv2.estimateAffinePartial2D(np.float32([p[m.queryIdx] for m in good]),np.float32([q[m.trainIdx] for m in good]),method=cv2.RANSAC,ransacReprojThreshold=4,maxIters=300); c=int(mask.sum()) if mask is not None else 0
 return c/max(1,min(len(d),len(e))),np.log1p(c)
def pair(a,b):return [np.mean(a[0]!=b[0]),np.mean(abs(a[1]-b[1])),*np.maximum(match(a,b),match(b,a))]
