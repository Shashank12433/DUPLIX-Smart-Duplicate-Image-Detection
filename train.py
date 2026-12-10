from pathlib import Path
from itertools import combinations
from io import BytesIO
import json,joblib,numpy as np,pandas as pd,sklearn
from PIL import Image
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV,KFold
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,balanced_accuracy_score,confusion_matrix
from features import describe,pair
ROOT=Path(__file__).resolve().parent
def load(folder,csv,group,augment=False):
 records=[]
 for r in pd.read_csv(folder/csv).to_dict('records'):
  raw=(folder/'images'/r['filename']).read_bytes(); records.append((r['filename'],r[group],describe(raw)))
  if augment and r['variant']=='original':
   im=Image.open(BytesIO(raw)).convert('RGB'); w,h=im.size
   for i,box in enumerate([(0,0,int(w*.65),int(h*.7)),(int(w*.25),int(h*.2),w,h)]):
    out=BytesIO(); im.crop(box).save(out,format='JPEG',quality=65); records.append((r['filename']+f'_crop{i}',r[group],describe(out.getvalue())))
 return records
def pairs(records):
 X=[]; y=[]; groups=[]; names=[]; exact=[]
 for a,b in combinations(records,2):
  X.append(pair(a[2],b[2])); y.append(int(a[1]==b[1])); groups.append((a[1],b[1])); names.append((a[0],b[0])); exact.append(a[2][-1]==b[2][-1])
 return np.array(X),np.array(y),np.array(groups),names,np.array(exact)
def run():
 X,y,g,_,_=pairs(load(ROOT/'dataset','labels.csv','source_group',True)); families=np.unique(g); folds=[]
 for tr,va in KFold(5,shuffle=True,random_state=42).split(families):
  folds.append((np.flatnonzero(np.isin(g,families[tr]).all(axis=1)),np.flatnonzero(np.isin(g,families[va]).all(axis=1))))
 search=GridSearchCV(Pipeline([('scale',StandardScaler()),('knn',KNeighborsClassifier())]),{'knn__n_neighbors':[1,3,5,7,11,15],'knn__weights':['uniform','distance'],'knn__metric':['euclidean','manhattan','cosine']},cv=folds,scoring='f1',n_jobs=1); search.fit(X,y); print(search.best_params_,search.best_score_,flush=True)
 Xt,yt,_,names,exact=pairs(load(ROOT/'unseen_test','image_labels.csv','family')); pred=search.predict(Xt); final=np.maximum(pred,exact)
 def metrics(p):return dict(accuracy=accuracy_score(yt,p),precision=precision_score(yt,p,zero_division=0),recall=recall_score(yt,p),f1=f1_score(yt,p),balanced_accuracy=balanced_accuracy_score(yt,p),confusion=confusion_matrix(yt,p).tolist())
 report={'knn':metrics(pred),'system':metrics(final),'validation_f1':search.best_score_,'params':search.best_params_,'training_pairs':len(y),'test_pairs':len(yt),'sklearn':sklearn.__version__}; print(report,flush=True); (ROOT/'models').mkdir(exist_ok=True); joblib.dump({'pipeline':search.best_estimator_,'report':report},ROOT/'models/duplix_knn_v3.joblib'); (ROOT/'metrics.json').write_text(json.dumps(report,indent=2)); pd.DataFrame({'image_a':[a for a,b in names],'image_b':[b for a,b in names],'actual':yt,'knn':pred,'system':final}).to_csv(ROOT/'test_predictions.csv',index=False); pd.DataFrame(search.cv_results_).to_csv(ROOT/'grid_results.csv',index=False)
if __name__=='__main__':run()
