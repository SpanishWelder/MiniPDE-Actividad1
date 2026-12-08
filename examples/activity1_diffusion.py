from pathlib import Path
import sys, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from minipde.diffusion import solve,manufactured,physical
root=Path(__file__).resolve().parents[1]; out=root/'figures';out.mkdir(exist_ok=True)
k,exact,q,u0,H,ambient=manufactured()
rows=[]
for N in (21,41,81,161):
    x=np.linspace(0,1,N); r=solve(x,k,q,u0,H,ambient)
    e=r['u']-exact(x); h=x[1]-x[0]
    rows.append(dict(N=N,h=h,Linf=np.max(np.abs(e)),L2=np.sqrt(h*np.sum(e*e)),residual=r['residual'],balance=r['balance'],solver=r['solver_difference']))
for j,row in enumerate(rows):
    row['p']=float('nan') if j==0 else np.log(rows[j-1]['Linf']/row['Linf'])/np.log(2)
with open(out/'resultados.csv','w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
x=np.linspace(0,1,161);r=solve(x,k,q,u0,H,ambient)
plt.figure(figsize=(6.6,3.5));plt.plot(x,exact(x),label='Exacta');plt.plot(x,r['u'],'--',label='Numérica, N=161');plt.xlabel('Posición x (m)');plt.ylabel('Temperatura u (K)');plt.legend();plt.tight_layout();plt.savefig(out/'manufacturada.png',dpi=180);plt.close()
h=np.array([z['h'] for z in rows]); e=np.array([z['Linf'] for z in rows]); e2=np.array([z['L2'] for z in rows]);
plt.figure(figsize=(6.6,3.5));plt.loglog(h,e,'o-',label='Error L∞');plt.loglog(h,e2,'s-',label='Error L2');plt.loglog(h,e[0]*(h/h[0])**2,':',label='Referencia h²');plt.xlabel('Paso de malla h (m)');plt.ylabel('Error (K)');plt.legend();plt.tight_layout();plt.savefig(out/'convergencia.png',dpi=180);plt.close()
k,q,u0,H,ambient=physical();x=np.linspace(0,.1,161);r=solve(x,k,q,u0,H,ambient)
plt.figure(figsize=(6.6,3.5));plt.plot(x,r['u']);plt.xlabel('Posición x (m)');plt.ylabel('Temperatura u (K)');plt.tight_layout();plt.savefig(out/'fisico.png',dpi=180);plt.close()
print('N h Linf L2 p residual balance diferencia_solver')
for z in rows: print(z)
print('Fisico: u(L)=',r['u'][-1], 'balance=',r['balance'],'residuo=',r['residual'])
