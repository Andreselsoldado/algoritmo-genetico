# Algoritmo genético: max x*sin(10*pi*x)+1 en [-1, 2]

## Instalación
Requiere Python 3.10 o superior (en Linux, además, el paquete python3-tk).

    pip install -r requirements.txt

## Ejecución
    python gui.py            # interfaz gráfica
    python ga.py             # consola, usa config.json
    python ga.py --menu      # menú interactivo
    python experimentos.py   # genera los datos en resultados/
    python -m unittest -v    # pruebas

## Datos
No hay dataset externo: experimentos.py es el generador. Produce
resultados/corridas.csv (270 corridas) y resultados/resumen.json.
Los tiempos cambian entre equipos; las soluciones se repiten con la semilla.
