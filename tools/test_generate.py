import sys, pathlib, importlib
sys.path.insert(0, str(pathlib.Path().resolve() / 'src'))
importlib.invalidate_caches()
from vectorized_stochastic_processes_on_manifolds.random_generators import generate
import torch
print('CALLING GENERATE')
X=torch.rand((2,2),dtype=torch.float64)*2*3.14159

def inside(x):
    return (x[:,0]>=0)&(x[:,0]<=2*3.14159)&(x[:,1]>=0)&(x[:,1]<=2*3.14159)

def immersion(x):
    a,c=1.0,4.0
    x0,y0=x[:,0],x[:,1]
    return torch.stack([(c+a*torch.cos(y0))*torch.cos(x0),(c+a*torch.cos(y0))*torch.sin(x0),a*torch.sin(y0)],dim=-1)

V,pos=generate(initial_points=X,inside_criterion=inside,immersion=immersion,process='AR1',n_steps=1,v_scale=0.1)
print('DONE', V.shape, pos.shape)
