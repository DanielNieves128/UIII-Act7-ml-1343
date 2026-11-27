
# =====================================================
# EJEMPLO 45: PREDICCION DEL USO DE CPU
# Aprendizaje Supervisado - Regresion Lineal
# Daniel Nieves NC=1343
# =====================================================

# 1. IMPORTAR LIBRERIAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS (30 registros simulados)
np.random.seed(42)

procesos = np.random.randint(5, 51, 30)

# Uso de CPU generado mediante una formula y ruido
uso_cpu = 8 + 1.6 * procesos + np.random.normal(0, 5, 30)

# Crear tabla de datos
datos = pd.DataFrame({
    'Procesos_activos': procesos,
    'Uso_CPU': uso_cpu
})

print("DATOS DE PROCESOS Y USO DE CPU:")
print(datos.head())

# 3. SEPARAR DATOS DE ENTRENAMIENTO Y PRUEBA
X = datos[['Procesos_activos']]
y = datos['Uso_CPU']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. REALIZAR PREDICCIONES
predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print("\nRESULTADOS DEL MODELO:")
print(f"Error cuadratico medio (MSE): {mse:.2f}")
print(f"Coeficiente de determinacion R2: {r2:.3f}")

print(
    f"Formula aprendida: CPU = "
    f"{modelo.intercept_:.2f} + "
    f"{modelo.coef_[0]:.2f} * Procesos"
)

# 7. PREDECIR UN CASO NUEVO
nuevos_procesos = pd.DataFrame({
    'Procesos_activos': [35]
})

prediccion_cpu = modelo.predict(nuevos_procesos)

print("\nPREDICCION DE UN CASO NUEVO:")
print(f"Para 35 procesos activos, el uso de CPU "
      f"predicho es: {prediccion_cpu[0]:.2f}%")

# 8. VISUALIZAR LOS RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Datos de entrenamiento
sns.scatterplot(
    x=X_train['Procesos_activos'],
    y=y_train,
    color='blue',
    s=80,
    label='Entrenamiento'
)

# Datos de prueba
sns.scatterplot(
    x=X_test['Procesos_activos'],
    y=y_test,
    color='red',
    s=80,
    marker='X',
    label='Prueba'
)

# Linea de regresion
x_linea = pd.DataFrame({
    'Procesos_activos': np.linspace(
        procesos.min(), procesos.max(), 100
    )
})

y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea['Procesos_activos'],
    y_linea,
    color='green',
    linewidth=2,
    label='Linea de regresion'
)

# Prediccion nueva
plt.scatter(
    35,
    prediccion_cpu[0],
    color='orange',
    s=180,
    marker='*',
    label='Nueva prediccion'
)

plt.title('Prediccion del uso de CPU', fontsize=14)
plt.xlabel('Numero de procesos activos')
plt.ylabel('Uso de CPU (%)')
plt.legend()
plt.tight_layout()
plt.show()
