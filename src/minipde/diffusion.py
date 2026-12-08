"""Difusion estacionaria 1D: volumenes de control nodales conservativos."""
import numpy as np

def assemble(x, conductivity, source, u0, convection, ambient):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError('La malla debe ser creciente y contener >=3 nodos')
    dx = np.diff(x)
    if not np.allclose(dx, dx[0], rtol=1e-10, atol=1e-12):
        raise ValueError('Esta implementacion requiere malla uniforme')
    k = np.asarray(conductivity(x), dtype=float)
    q = np.asarray(source(x), dtype=float)
    if k.shape != x.shape or q.shape != x.shape or not np.all(np.isfinite(k)) or not np.all(np.isfinite(q)) or np.any(k <= 0):
        raise ValueError('k y q deben ser finitos, con k > 0')
    if not np.all(np.isfinite([u0, convection, ambient])) or convection <= 0:
        raise ValueError('Datos de frontera invalidos')
    n = len(x); d = dx[0]
    ki = 2*k[:-1]*k[1:]/(k[:-1]+k[1:])
    A = np.zeros((n,n)); b = np.zeros(n)
    A[0,0] = 1; b[0] = u0
    for i in range(1,n-1):
        left = ki[i-1]/d; right = ki[i]/d
        A[i,i-1] = -left; A[i,i] = left+right; A[i,i+1] = -right
        b[i] = q[i]*d
    left = ki[-1]/d
    A[-1,-2] = -left; A[-1,-1] = left+convection
    b[-1] = q[-1]*d/2+convection*ambient
    return A,b,ki

def thomas(A,b):
    """Eliminacion tridiagonal con comprobacion de pivotes."""
    a=np.diag(A,-1).copy(); d=np.diag(A).copy(); c=np.diag(A,1).copy(); r=b.copy().astype(float)
    for i in range(1,len(d)):
        if abs(d[i-1]) < 1e-14: raise ArithmeticError('Pivote nulo')
        m=a[i-1]/d[i-1]; d[i]-=m*c[i-1]; r[i]-=m*r[i-1]
    if abs(d[-1]) < 1e-14: raise ArithmeticError('Pivote nulo')
    u=np.empty_like(r); u[-1]=r[-1]/d[-1]
    for i in range(len(d)-2,-1,-1): u[i]=(r[i]-c[i]*u[i+1])/d[i]
    return u

def solve(x,k,q,u0,H,ambient):
    A,b,ki=assemble(x,k,q,u0,H,ambient)
    u=np.linalg.solve(A,b)
    alt=thomas(A,b)
    d=x[1]-x[0]
    flux_left=-ki[0]*(u[1]-u[0])/d
    flux_right=H*(u[-1]-ambient)
    # Balance sobre [x_1/2,L], suma de volumenes de control i=1,...,N-1.
    source_total=d*(np.sum(q(x)[1:-1])+0.5*q(x)[-1])
    return dict(u=u, A=A,b=b,other=alt,residual=np.linalg.norm(A@u-b),
                solver_difference=np.max(np.abs(u-alt)),
                balance=abs(flux_right-flux_left-source_total),
                flux_left=flux_left,flux_right=flux_right)

def manufactured():
    k=lambda x:2+x
    u=lambda x:300+20*x+10*x*x
    q=lambda x:-60-40*x
    return k,u,q,300.,12.,340.

def physical():
    k=lambda x:12*(1+0.8*x/0.1)
    q=lambda x:np.full_like(x,5000.)
    return k,q,350.,35.,293.15
