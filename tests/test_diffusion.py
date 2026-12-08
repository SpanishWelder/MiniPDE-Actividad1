import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pytest
from minipde.diffusion import assemble,solve,manufactured

def test_ensamblaje_constante():
    x=np.linspace(0,1,5)
    A,b,_=assemble(x,lambda x:np.ones_like(x)*2,lambda x:np.zeros_like(x),300,10,290)
    assert np.allclose(A[2,1:4],[-8,16,-8])
    assert np.allclose(A[-1,-2:],[-8,18])

def test_frontera_robin_y_balance():
    x=np.linspace(0,1,41)
    r=solve(x,lambda x:np.ones_like(x)*2,lambda x:np.zeros_like(x),310,10,290)
    assert abs(r['flux_right']-r['flux_left'])<1e-9
    assert r['balance']<1e-9

def test_referencia_convergencia():
    k,u,q,u0,H,ambient=manufactured()
    errors=[]
    for n in [21,41,81]:
        x=np.linspace(0,1,n);r=solve(x,k,q,u0,H,ambient)
        errors.append(np.max(abs(r['u']-u(x))))
        assert r['residual']<1e-8
        assert r['solver_difference']<1e-8
    assert errors[2]<errors[1]<errors[0]
    assert 1.7<np.log2(errors[1]/errors[2])<2.3

def test_datos_invalidos():
    with pytest.raises(ValueError): assemble(np.array([0,.5,1]),lambda x:-np.ones_like(x),lambda x:x,300,10,290)
