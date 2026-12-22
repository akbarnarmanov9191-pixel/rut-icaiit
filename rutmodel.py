"""Data-driven modelling of wheel-tracking rut development.
Part 1: rut-growth models fitted to measured h(N) curves (power, logarithmic, Tseng-Lytton);
        shortened-test validation (fit N<=5000, predict N=5500..10000).
Part 2: segmented-regression detection of rut-growth stages.
Part 3: temperature-binder-mixture prediction of final rut depth with LOOCV and comparison.
Part 4: binder/mixture selection algorithm from air temperature.
"""
import json, numpy as np, openpyxl, warnings
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
warnings.filterwarnings('ignore')
rng=np.random.default_rng(0)
# ---------------- data
wb=openpyxl.load_workbook('data/rut_curves.xlsx',data_only=True); ws=wb['Egri chiziqlar']
N=np.array([ws.cell(r,1).value for r in range(4,33)],float)
curves=[]
for c in range(2,20):
    ag,t=ws.cell(2,c).value.replace('Dolomite','Dolomit').replace('Granite','Granit').split(); T=int(ws.cell(3,c).value.split()[0])
    h=np.array([ws.cell(4+i,c).value if ws.cell(4+i,c).value is not None else np.nan for i in range(29)],float)
    m=~np.isnan(h); curves.append(dict(id=f'{ag[0]}{t}{T}',T=T,N=N[m],h=h[m]))
# ---------------- models
def power(N,a,b): return a*N**b
def logm(N,a,b): return a+b*np.log(N)
def tseng(N,h0,rho,beta): return h0*np.exp(-(rho/N)**beta)
models={'Power law':(power,[0.1,0.4],([0,0],[50,1.5])),
        'Logarithmic':(logm,[0,1],([-50,0],[50,50])),
        'Tseng-Lytton':(tseng,[15,2000,0.4],([0.1,1,0.05],[200,1e7,3]))}
def fit(fn,p0,bnd,x,y):
    p,_=curve_fit(fn,x,y,p0=p0,bounds=bnd,maxfev=50000); return p
res={k:dict(rmse=[],aic=[],r2=[],ext=[],extrel=[]) for k in models}
params={k:[] for k in models}
for cv in curves:
    x,y=cv['N'],cv['h']; n=len(x)
    for k,(fn,p0,b) in models.items():
        p=fit(fn,p0,b,x,y); e=y-fn(x,*p); sse=(e**2).sum(); kpar=len(p)
        res[k]['rmse'].append(np.sqrt(sse/n)); res[k]['aic'].append(n*np.log(sse/n)+2*kpar)
        res[k]['r2'].append(1-sse/((y-y.mean())**2).sum()); params[k].append(p.tolist())
        # shortened test: fit N<=5000, predict last point
        tr=x<=5000
        if cv['N'][-1]==10000:
            p2=fit(fn,p0,b,x[tr],y[tr]); pred=fn(x[~tr],*p2)
            res[k]['ext'].append(np.sqrt(((y[~tr]-pred)**2).mean()))
            res[k]['extrel'].append(abs(pred[-1]-y[-1])/y[-1]*100)
summ1={k:{m:(float(np.mean(v)),float(np.min(v)),float(np.max(v))) for m,v in d.items() if v} for k,d in res.items()}
bpow=np.array([p[1] for p in params['Power law']]); Ts=np.array([c['T'] for c in curves])
bstat={T:(float(bpow[Ts==T].min()),float(bpow[Ts==T].max()),float(bpow[Ts==T].mean())) for T in (50,60,70)}
# AIC wins
wins={k:0 for k in models}
for i in range(len(curves)):
    best=min(models,key=lambda k:res[k]['aic'][i]); wins[best]+=1
# ---------------- Part 2 stages: segmented regression with two breakpoints on (N, h)
def seg2(x,y,cands):
    best=None
    for i,b1 in enumerate(cands):
        for b2 in cands[i+1:]:
            X=np.column_stack([np.ones_like(x),x,np.clip(x-b1,0,None),np.clip(x-b2,0,None)])
            c,*_=np.linalg.lstsq(X,y,rcond=None); sse=((y-X@c)**2).sum()
            if best is None or sse<best[0]: best=(sse,b1,b2,c)
    return best
cands=[250,500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000,6500,7000]
stages=[];share=[]
for cv in curves:
    sse,b1,b2,c=seg2(cv['N'],cv['h'],cands)
    s1,s2,s3=c[1],c[1]+c[2],c[1]+c[2]+c[3]
    stages.append((cv['id'],b1,b2,s1*1000,s2*1000,s3*1000))
    h1000=np.interp(1000,cv['N'],cv['h']); share.append(h1000/cv['h'][-1])
b1s=np.array([s[1] for s in stages]); b2s=np.array([s[2] for s in stages])
r2=np.array([s[4] for s in stages]); r1=np.array([s[3] for s in stages]); r3=np.array([s[5] for s in stages])
summ2=dict(b1=(int(b1s.min()),int(b1s.max()),float(np.median(b1s))),b2=(int(b2s.min()),int(b2s.max()),float(np.median(b2s))),
           rate1_over_rate2=(float((r1/r2).min()),float((r1/r2).max())),share1000=(float(min(share)),float(max(share))))
# ---------------- Part 3: final rut depth model on Series II (article Table 6)
# NOTE (v1.2): the final rut-depth values below are those of v1.0/v1.1 and are superseded by data/final_rut_depth.csv
# and revision/final_model_round2.py. The rut-growth part of this script is still valid.
S2={('A','BND 60/90'):[3.26,4.38,8.51],('A','BND 50/70'):[1.85,3.85,4.62],('A','PMB 40'):[1.58,3.38,4.06],
('B','BND 60/90'):[3.90,4.79,9.15],('B','BND 50/70'):[1.61,2.82,6.09],('B','PMB 40'):[1.44,2.41,5.18],
('V','BND 60/90'):[5.97,7.70,None],('V','BND 50/70'):[5.29,6.81,14.08],('V','PMB 40'):[5.07,6.55,12.15]}
rows=[(t,b,T,h) for (t,b),hs in S2.items() for T,h in zip((50,60,70),hs) if h]
def feats(t,b,T,quad=True):
    z=(T-60)/10; f=[z,z*z if quad else 0,t=='B',t=='V',b=='BND 50/70',b=='PMB 40']; return np.array(f,float)
Xa=np.array([feats(*r[:3]) for r in rows]); y=np.array([r[3] for r in rows])
def loocv(make,logt):
    pred=np.zeros(len(y))
    for i in range(len(y)):
        m=np.ones(len(y),bool); m[i]=False; mdl=make()
        mdl.fit(Xa[m],np.log(y[m]) if logt else y[m]); p=mdl.predict(Xa[i:i+1])[0]
        pred[i]=np.exp(p) if logt else p
    e=pred-y; return dict(rmse=float(np.sqrt((e**2).mean())),mae=float(abs(e).mean()),mape=float((abs(e)/y).mean()*100),
                          r2=float(1-(e**2).sum()/((y-y.mean())**2).sum())),pred
cmp3={}
cmp3['Linear regression (h)'],plin=loocv(LinearRegression,False)
cmp3['Exponential model (ln h)'],pexp=loocv(LinearRegression,True)
cmp3['Random forest (h)'],prf=loocv(lambda:RandomForestRegressor(n_estimators=500,min_samples_leaf=2,random_state=0),False)
# full-data exponential model coefficients
full=LinearRegression().fit(Xa,np.log(y)); coef=dict(b0=float(full.intercept_),**{k:float(v) for k,v in zip(['z','z2','B','V','BND5070','PMB'],full.coef_)})
def predict(t,b,T): return float(np.exp(full.predict(feats(t,b,T)[None])[0]))
# censored point check
cens=predict('V','BND 60/90',70)
# ---------------- Part 4: selection algorithm
order=[('B','BND 60/90'),('A','BND 60/90'),('B','BND 50/70'),('A','BND 50/70'),('B','PMB 40'),('A','PMB 40')]  # increasing cost/stiffness
def Ts_from_Ta(Ta): return 3.55*Ta-92.1
def select(Ta,limit):
    Ts=Ts_from_Ta(Ta); T=min(Ts,70.0)
    for t,b in order:
        h=predict(t,b,T)
        if h<=limit: return Ts,t,b,h
    return Ts,None,None,None
alg=[]
for Ta in (40,41,42,43,44,45,46):
    for lim in (4.0,6.5):
        Ts,t,b,h=select(Ta,lim); alg.append((Ta,round(Ts,1),lim,t,b,None if h is None else round(h,2)))
out=dict(summ1=summ1,wins=wins,bstat=bstat,summ2=summ2,stages=stages,cmp3=cmp3,coef=coef,cens=cens,alg=alg,
         ncurves=len(curves),npoints=int(sum(len(c['N']) for c in curves)),nS2=len(rows),
         pexp=[(r[0],r[1],r[2],r[3],round(float(p),2)) for r,p in zip(rows,pexp)],plin=[float(v) for v in plin],prf=[float(v) for v in prf],
         r3r2=(float((r3/r2).min()),float((r3/r2).max())))
json.dump(out,open('results.json','w'),indent=1,default=float)
print(json.dumps({k:out[k] for k in ('summ1','wins','bstat','summ2','cmp3','coef','cens','ncurves','npoints','nS2')},indent=1,default=float))
for a in alg: print(a)
