# MiniPDE - Actividad 1
Difusion estacionaria 1D con k variable, Dirichlet en x=0 y Robin en x=L.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python examples/activity1_diffusion.py
```
Los resultados y graficas se generan en `figures/`. El codigo utiliza NumPy y un solver tridiagonal propio (Thomas). La malla es uniforme. La magnitud `balance` se calcula sobre el dominio de control [x_1/2,L].

Para la entrega, subir este directorio a un repositorio Git individual, revisar los resultados y crear la etiqueta `actividad1-v1.0`; incorporar al informe la URL y el hash corto reales. No se ha creado un repositorio remoto ni se declara un commit inexistente.
