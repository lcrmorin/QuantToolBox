import json,sys,hashlib,importlib
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize,root
from quanttoolbox.config import EstimationConfig
wmod=importlib.import_module('quanttoolbox.econometrics.whittle')
rng=np.random.default_rng(42);n=3000;mu=np.zeros(n)
for t in range(1,n):mu[t]=mu[t-1]+rng.standard_normal()*.2
y=mu+rng.standard_normal(n)*.5
dy=np.diff(y);freq=2*np.pi*np.arange(len(dy))/len(dy);w=2*(1-np.cos(freq));p=np.abs(np.fft.fft(dy))**2/len(dy)
def score(t):
 a,b=t;v=w*a*a+b*b;s=1/v-p/v**2
 return np.array([a*np.sum(w*s),b*np.sum(s)])
def hess(t):
 a,b=t;v=w*a*a+b*b;s=1/v-p/v**2;d=-1/v**2+2*p/v**3
 return np.array([[np.sum(w*s)+2*a*a*np.sum(w*w*d),2*a*b*np.sum(w*d)],[2*a*b*np.sum(w*d),np.sum(s)+2*b*b*np.sum(d)]])
captures=[]
def capture(*args,**kwargs):
 res=minimize(*args,**kwargs); captures.append({'status':int(res.status),'message':str(res.message),'nit':int(res.nit),'nfev':int(res.nfev),'jac':res.jac.tolist(),'jac_inf_norm':float(np.max(np.abs(res.jac))),'objective':float(res.fun),'analytic_gradient_used':kwargs['jac'] is not None});return res
wmod.minimize=capture
rows=[]
for tol in [1e-8,1e-7,1e-6,1e-5]:
 fit=wmod.whittle_local_level(y,np.ones(2),config=EstimationConfig(tol=tol))
 rows.append({'tol':tol,'converged':bool(fit.converged),'theta':fit.theta.tolist(),'independent_score':score(fit.theta).tolist(),**captures[-1]})
ref=root(score,np.array(rows[-1]['theta']),jac=hess,options={'xtol':1e-12})
report={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'data_sha256':hashlib.sha256(y.tobytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(wmod.__file__).read_bytes()).hexdigest(),'fits':rows,'score_root':{'success':bool(ref.success),'theta':ref.x.tolist(),'score':score(ref.x).tolist(),'hessian_eigenvalues':np.linalg.eigvalsh(hess(ref.x)).tolist()},'max_coefficient_gaps_to_root':[float(np.max(np.abs(np.array(row['theta'])-ref.x))) for row in rows]}
Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
