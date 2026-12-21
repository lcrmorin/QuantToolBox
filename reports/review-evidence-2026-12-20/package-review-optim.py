"""Read-only numerical review reproductions; no package files are modified."""
import json
import numpy as np
from quanttoolbox.optim.bisection import bisection, bisection2
from quanttoolbox.portfolio.mean_variance import mvo_portfolio, mvo_target_portfolio

roots=np.array([0., .5]); a=np.zeros(2); b=np.ones(2)
plain=bisection(lambda x:x-roots,a,b)
stateful=bisection2(lambda x,z:(x-roots,x.copy()),a,b,np.zeros(2))[0]
invalid=bisection(lambda x:x-np.array([.5,2.]),a,b)
mu=np.array([.01,.02]); cov=np.eye(2)
known=mvo_portfolio(mu,cov,gamma=20,lb=0,ub=1)
default=mvo_target_portfolio(mu,cov,.016,problem='mu',lb=0,ub=1)[0]
wide=mvo_target_portfolio(mu,cov,.016,problem='mu',lb=0,ub=1,gamma_bracket=(0,100))[0]
print(json.dumps({
 'mixed_endpoint_roots':{'expected':roots.tolist(),'bisection':plain.tolist(),'bisection2':stateful.tolist()},
 'independent_invalid_bracket':{'expected':['0.5','NaN'],'actual':invalid.tolist()},
 'documented_mvo_search_limit':{'target':.016,'known_feasible_weights':known.weights.tolist(),'known_feasible_return':known.expected_return,'default_weights':default.weights.tolist(),'wider_bracket_weights':wide.weights.tolist(),'wider_bracket_return':wide.expected_return,'wider_bracket_gamma':wide.gamma},
},indent=2))
assert np.allclose(plain,[1,.5]) and np.allclose(stateful,[1,.5])
assert np.isnan(invalid).all()
assert np.isnan(default.weights).all() and np.isclose(known.expected_return,.016)
assert np.isclose(wide.expected_return,.016)
