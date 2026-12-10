from threadpoolctl import threadpool_limits
threadpool_limits(1)
from train import *
from verify import decision
from PIL import ImageEnhance
import shutil

def evaluate(folder, csv, group, output):
 clf=joblib.load(ROOT/'models/duplix_knn_v3.joblib')['pipeline']; records=load(folder,csv,group); rows=[]
 comb=list(combinations(records,2)); X=[pair(a[2],b[2]) for a,b in comb]; votes=clf.predict_proba(X)[:,list(clf.classes_).index(1)];
 for (a,b),x,v in zip(comb,X,votes):
  from verify import crop_score
  s=crop_score(a[2],b[2]) if .35<=v<.5 else 0.; p=int(a[2][-1]==b[2][-1] or v>=.5 or (.35<=v and (s>=.90 or (x[2]>=.18 and x[3]>=3.4)))); rows.append(dict(image_a=a[0],image_b=b[0],actual=int(a[1]==b[1]),knn=int(v>=.5),system=p,vote=v,crop_score=s))
 df=pd.DataFrame(rows); df.to_csv(ROOT/(output+'.csv'),index=False); y=df.actual;p=df.system
 m=dict(accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p),f1=f1_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),confusion=confusion_matrix(y,p).tolist(),pairs=len(y)); print(output,m,flush=True);return m
if __name__=='__main__':
 report={ 'regression':evaluate(ROOT/'unseen_test','image_labels.csv','family','regression_predictions'), 'fresh':evaluate(ROOT/'fresh_test','image_labels.csv','family','fresh_predictions')};(ROOT/'verification.json').write_text(json.dumps(report,indent=2))
