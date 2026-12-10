import cv2,numpy as np
# Compare a cropped view against a larger view at multiple relative scales.
def crop_score(a,b):
 best=0.
 for x,y in [(a[1],b[1]),(b[1],a[1])]:
  for s in np.linspace(.40,1,16):
   n=round(64*s); t=cv2.resize(x,(n,n),interpolation=cv2.INTER_AREA)
   if t.std()<.025 or y.std()<.025:continue
   best=max(best,float(cv2.matchTemplate(y,t,cv2.TM_CCOEFF_NORMED).max()))
 return best

def decision(clf,a,b,x):
 vote=float(clf.predict_proba([x])[0,list(clf.classes_).index(1)])
 score=crop_score(a,b) if .35<=vote<.5 else 0.
 exact=a[-1]==b[-1]
 return int(exact or vote>=.5 or (vote>=.35 and (score>=.90 or (x[2]>=.18 and x[3]>=3.4)))),vote,score
