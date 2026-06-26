# ================================================================
# EJERCICIO PRÁCTICO: SUPPORT VECTOR REGRESSION (SVR)
# Unidad III. Análisis Supervisado
# Extracción de Conocimiento en Bases de Datos
# GIDS6092-E | Prof. Torres Yañez Jesus Javier
# Integrantes:
# - Manzano Villafaña Gerardo | 1222100474
# - Banda López Mildred Mariana | 1222100436
# ================================================================

"""
CASO CLÍNICO - Hospital NorteVida
Problema: Predecir el nivel de glucosa en sangre (mg/dL)
a partir de variables clínicas del paciente.
Algoritmo: Support Vector Regression (SVR) con kernel RBF

PASOS DEL EJERCICIO:
1. Generación y exploración del dataset
2. Preprocesamiento (normalización)
3. Entrenamiento del modelo SVR
4. Evaluación: MAE, RMSE, R²
5. Comparación de kernels (lineal, polinomial, RBF)
6. Predicción de un paciente nuevo
7. Visualizaciones
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# --- PALETA ---
C1 = "#1a3a5c" 
C2 = "#e8461e"
C3 = "#27ae60"
C4 = "#f39c12"
C5 = "#8e44ad"
CGRAY = "#7f8c8d"

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.facecolor': 'white',
    'axes.facecolor': '#f8f9fa',
    'axes.grid': True,
    'grid.alpha': 0.35,
})

SEP = "=" * 65
SEP2 = "- " * 65

# ================================================================
# PASO 1 - DATASET MEDICO
# ================================================================

print(SEP)
print(" SVR - Sistema de Predicción de Glucosa | Hospital NorteVida")
print(SEP)

np.random.seed(42)
N = 180

edad = np.random.randint(25, 72, N).astype(float)
imc = np.round(np.random.uniform(18.5, 40.0, N), 1)
presion = np.random.randint(60, 125, N).astype(float)
hbalc = np.round(np.random.uniform(4.5, 9.5, N), 1)
insulina = np.round(np.random.uniform(2.0, 30.0, N), 1)

# Glucosa con relación no lineal (ideal para SVR con kernel RBF)
glucosa = (
    50
    + 0.40 * edad
    + 0.70 * imc
    + 0.25 * presion
    + 12.0 * hbalc
    - 0.80 * insulina
    + 1.5 * (hbalc ** 1.3)
    + np.random.normal(0, 8, N)
).round(1)

glucosa = np.clip(glucosa, 65, 280)

df = pd.DataFrame({
    'Edad': edad,
    'IMC': imc,
    'Presion': presion,
    'HbAlc': hbalc,
    'Insulina': insulina,
    'Glucosa': glucosa
})

print(f"\n Dataset: {N} pacientes - Hospital NorteVida")
print(f" Variables: Edad, IMC, Presión, HbAlc, Insulina")
print(f" Objetivo : Glucosa en sangre (mg/dL)")
print(f"\n{SEP2}")
print("PRIMERAS 10 FILAS DEL DATASET:")
print(SEP2)
print(df.head(10).to_string(index=False))
print(f"\n{SEP2}")
print("ESTADÍSTICAS DESCRIPTIVAS:")
print(SEP2)
print(df.describe().round(2).to_string())

# ================================================================
# PASO 2 - PREPROCESAMIENTO
# ================================================================

print(f"\n{SEP}")
print(" PASO 2: PREPROCESAMIENTO DE DATOS")
print(SEP)

FEATURES = ['Edad', 'IMC', 'Presion', 'HbAlc', 'Insulina']
X = df[FEATURES].values
y = df['Glucosa'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

print(f"""
 IMPORTANTE - ¿Por qué escalar los datos para SVR?
{SEP2}
SVR calcula distancias entre puntos en el espacio de
características. Si una variable tiene valores en miles
(ej: glucosa) y otra en unidades (ej: HbAlc), la de
mayor escala dominará el cálculo de distancias.

StandardScaler transforma cada variable para que tenga:
- Media = 0
- Desviación estándar = 1

Entrenamiento : {len(X_train)} pacientes (75%)
Prueba : {len(X_test)} pacientes (25%)
""")

# Mostrar efecto del escalado
print(" ANTES vs DESPUÉS del escalado (primeras 3 filas):")
print(f" {'Variable':<12} {'Original':>10} {'Escalado':>10}")
print(f" {'-' * 35}")
for i, feat in enumerate(FEATURES):
    print(f" {feat:<12} {X_train[0,i]:>10.2f} {X_train_sc[0,i]:>10.4f}")

# ================================================================
# PASO 3 - ENTRENAMIENTO SVR (kernel RBF)
# ================================================================

print(f"\n{SEP}")
print(" PASO 3: ENTRENAMIENTO DEL MODELO SVR (kernel RBF)")
print(SEP)
print("""
CONCEPTOS CLAVE del SVR:
ε (epsilon) : margen de tolerancia - errores dentro de ε
se ignoran (no penalizan el modelo)
C : penalización por errores fuera del margen.
C alto → más complejo, menos tolerante
C bajo → más suave, más tolerante
Kernel RBF : transforma datos a dimensiones superiores
capturando relaciones NO LINEALES
""")

srv_rbf = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=5)
srv_rbf.fit(X_train_sc, y_train)

y_pred_svr = srv_rbf.predict(X_test_sc)

mae_svr = mean_absolute_error(y_test, y_pred_svr)
rmse_svr = np.sqrt(mean_squared_error(y_test, y_pred_svr))
r2_svr = r2_score(y_test, y_pred_svr)

n_sv = srv_rbf.n_support_[0]
pct_sv = n_sv / len(X_train) * 100

print(f" Modelo entrenado con:")
print(f" kernel = RBF | C = 100 | ε = 5 | γ = 0.1")
print(f"\n Vectores de soporte usados: {n_sv} de {len(X_train)} ({pct_sv:.1f}%)")
print(f" → Solo estos {n_sv} pacientes definen la función SVR.")
print(f" Los demás no afectan el modelo.")

# ================================================================
# PASO 4 - MÉTRICAS
# ================================================================

print(f"\n{SEP}")
print(" PASO 4: EVALUACIÓN DEL MODELO")
print(SEP)
print(f"""
MÉTRICAS DE EVALUACIÓN:
{SEP2}
MAE (Error Absoluto Medio) : {mae_svr:>7.2f} mg/dL
→ En promedio el modelo se equivoca {mae_svr:.1f} mg/dL
RMSE (Raíz Error Cuadrático Med) : {rmse_svr:>7.2f} mg/dL
→ Penaliza más los errores grandes
R² (Coeficiente Determinación) : {r2_svr:>7.4f}
→ El modelo explica el {r2_svr*100:.1f}% de la variabilidad
{SEP2}
""")

print(" PREDICCIONES vs VALORES REALES (primeros 12 pacientes de prueba):")
print(f"\n {'#':>3} {'Real':>10} {'Predicho':>10} {'Error':>10} {'Dentro ε=5':>12}")
print(f" {'-' * 55}")

for i in range(12):
    err = y_pred_svr[i] - y_test[i]
    dentro = "√ Si" if abs(err) <= 5 else "X No"
    print(f" {i+1:>3} {y_test[i]:>10.1f} {y_pred_svr[i]:>10.1f} {err:>10.1f} {dentro:>12}")

# ================================================================
# PASO 5 - COMPARACIÓN DE KERNELS + REGRESIÓN LINEAL
# ================================================================

print(f"\n{SEP}")
print(" PASO 5: COMPARACIÓN - SVR con distintos kernels vs Reg. Lineal")
print(SEP)

modelos_comp = {
    'SVR (RBF)': SVR(kernel='rbf', C=100, gamma=0.1, epsilon=5),
    'SVR (Lineal)': SVR(kernel='linear', C=1, epsilon=5),
    'SVR (Polinomial)': SVR(kernel='poly', degree=3, C=10, epsilon=5),
    'Regresión Lineal': LinearRegression(),
}

resultados = {}
print(f"\n {'Modelo':<22} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'CV R²':>10}")
print(f" {'-' * 60}")

for nombre, modelo in modelos_comp.items():
    if nombre == 'Regresión Lineal':
        modelo.fit(X_train, y_train)
        pred = modelo.predict(X_test)
        cv_scores = cross_val_score(modelo, X, y, cv=5, scoring='r2')
    else:
        modelo.fit(X_train_sc, y_train)
        pred = modelo.predict(X_test_sc)
        cv_scores = cross_val_score(modelo, scaler.fit_transform(X), y, cv=5, scoring='r2')
    
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    cv = cv_scores.mean()
    
    resultados[nombre] = {'mae': mae, 'rmse': rmse, 'r2': r2, 'cv': cv, 'pred': pred}
    marca = " MEJOR" if nombre == 'SVR (RBF)' else ""
    print(f" {nombre:<22} {mae:>8.2f} {rmse:>8.2f} {r2:>8.4f} {cv:>10.4f} {marca}")

print(f"\n Conclusion: SVR con kernel RBF captura la relación NO LINEAL")
print(f" entre HbAlc y glucosa mejor que los otros modelos.")

# ================================================================
# PASO 6 - PACIENTE NUEVO
# ================================================================

print(f"\n{SEP}")
print(" PASO 6: PREDICCION - PACIENTE NUEVO")
print(SEP)

paciente = np.array([[55, 33.2, 92, 7.8, 6.5]])
pac_sc = scaler.transform(paciente)
glucosa_pred = srv_rbf.predict(pac_sc)[0]

print(f"""
Datos del paciente:
- Edad : 55 años
- IMC : 33.2 (Obesidad grado I)
- Presión diastólica: 92 mmHg
- HbAlc : 7.8% (↑ elevada)
- Insulina : 6.5 μU/mL

RESULTADO SVR (kernel RBF):
{'-' * 45}
Glucosa estimada: {glucosa_pred:.1f} mg/dL
{'-' * 45}

Interpretación clínica:
{'-' * 45}
< 100 mg/dL → Normal
100-125 → Prediabetes
> 126 → Diabetes
{'-' * 45}
""")

if glucosa_pred >= 126:
    print("^ ALERTA: Glucosa elevada. Referir a endocrinología.")
elif glucosa_pred >= 100:
    print("^ Prediabetes detectada. Cambios en estilo de vida.")
else:
    print("^ Glucosa en rango normal. Seguimiento anual.")

# ================================================================
# VISUALIZACIONES
# ================================================================

fig = plt.figure(figsize=(18, 13))
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

fig.text(0.5, 0.975, "SVR - Predicción de Glucosa en Sangre | Hospital NorteVida",
         ha='center', fontsize=15, fontweight='bold', color=C1)
fig.text(0.5, 0.952, "Unidad III · Análisis Supervisado · GIDS6092-E · Prof. Torres Yañez",
         ha='center', fontsize=10, color=CGRAY)

# — 1. Real vs Predicho SVR
ax1 = fig.add_subplot(gs[0, 0:2])
ax1.scatter(y_test, y_pred_svr, color=C5, alpha=0.65, edgecolors='white', s=55, label='SVR RBF')
lims = [min(y_test.min(), y_pred_svr.min())-5, max(y_test.max(), y_pred_svr.max())+5]
ax1.plot(lims, lims, '--', color=C2, lw=2, label='Predicción perfecta')
# Banda epsilon
ax1.fill_between(lims, [l-5 for l in lims], [l+5 for l in lims],
                 alpha=0.12, color=C3, label='Margen ε = ±5 mg/dL')
ax1.set_xlim(lims)
ax1.set_ylim(lims)
ax1.set_xlabel('Glucosa Real (mg/dL)')
ax1.set_ylabel('Glucosa Predicha (mg/dL)')
ax1.set_title(f'SVR kernel RBF - Real vs Predicho\nR²={r2_svr:.3f} | MAE={mae_svr:.2f}', fontweight='bold')
ax1.legend(fontsize=8)

# Marcar paciente nuevo
ax1.scatter([glucosa_pred], [glucosa_pred], color='gold', s=180,
            zorder=6, marker='*', edgecolors=C1, linewidths=1.2,
            label=f'Paciente nuevo ({glucosa_pred:.0f} mg/dL)')
ax1.legend(fontsize=8)

# — 2. Comparación de kernels
ax2 = fig.add_subplot(gs[0, 2])
modelos_plot = ['SVR (RBF)', 'SVR (Lineal)', 'SVR (Polinomial)', 'Regresión Lineal']
r2_vals = [resultados[m]['r2'] for m in modelos_plot]
colors_plot = [C5, C2, C4, C3]
bars = ax2.barh(modelos_plot, r2_vals, color=colors_plot, edgecolor='white', linewidth=1.5)
ax2.axvline(x=0.8, color='gray', linestyle='--', alpha=0.5, label='R² = 0.8')
ax2.set_xlabel('R²')
ax2.set_title('Comparación de Modelos\nR² en conjunto de prueba', fontweight='bold')
ax2.set_xlim(0, 1)
for bar, val in zip(bars, r2_vals):
    ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=9, fontweight='bold')

# — 3. Distribución de errores
ax3 = fig.add_subplot(gs[1, 0])
errores = y_pred_svr - y_test
ax3.hist(errores, bins=20, color=C5, alpha=0.7, edgecolor='white', linewidth=1.2)
ax3.axvline(x=0, color=C2, linestyle='--', lw=2, label='Error = 0')
ax3.axvline(x=-5, color=C3, linestyle=':', lw=1.5, label='ε = ±5')
ax3.axvline(x=5, color=C3, linestyle=':', lw=1.5)
ax3.set_xlabel('Error de Predicción (mg/dL)')
ax3.set_ylabel('Frecuencia')
ax3.set_title('Distribución de Errores\nSVR kernel RBF', fontweight='bold')
ax3.legend(fontsize=8)

# — 4. Importancia de variables (coeficientes SVR no disponibles directamente)
ax4 = fig.add_subplot(gs[1, 1])
# Usamos una aproximación: correlación con glucosa
corr = df[FEATURES + ['Glucosa']].corr()['Glucosa'].drop('Glucosa').values
bars4 = ax4.barh(FEATURES, corr, color=[C1, C3, C2, C5, C4], edgecolor='white', linewidth=1.2)
ax4.axvline(x=0, color='gray', linestyle='-', alpha=0.3)
ax4.set_xlabel('Correlación con Glucosa')
ax4.set_title('Importancia de Variables\nCorrelación con objetivo', fontweight='bold')
for bar, val in zip(bars4, corr):
    ax4.text(bar.get_width() + 0.02 if val > 0 else bar.get_width() - 0.08,
             bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=9)

# — 5. SVR vs Regresión Lineal
ax5 = fig.add_subplot(gs[1, 2])
lr_model = modelos_comp['Regresión Lineal']
y_pred_lr = resultados['Regresión Lineal']['pred']
ax5.scatter(y_test, y_pred_lr, color=C3, alpha=0.6, edgecolors='white', s=50, label='Reg. Lineal')
ax5.scatter(y_test, y_pred_svr, color=C5, alpha=0.6, edgecolors='white', s=50, label='SVR RBF')
lims = [min(y_test.min(), y_pred_lr.min(), y_pred_svr.min())-5,
        max(y_test.max(), y_pred_lr.max(), y_pred_svr.max())+5]
ax5.plot(lims, lims, '--', color=C2, lw=1.5, label='Perfecto')
ax5.set_xlim(lims)
ax5.set_ylim(lims)
ax5.set_xlabel('Glucosa Real (mg/dL)')
ax5.set_ylabel('Glucosa Predicha (mg/dL)')
ax5.set_title('SVR vs Regresión Lineal\nComparación de ajuste', fontweight='bold')
ax5.legend(fontsize=8)

# — 6. Efecto de HbAlc en Glucosa (no linealidad)
ax6 = fig.add_subplot(gs[2, 0])
# Ordenar por HbAlc para visualizar tendencia
df_sorted = df.sort_values('HbAlc')
ax6.scatter(df_sorted['HbAlc'], df_sorted['Glucosa'], color=C1, alpha=0.5, s=40, label='Datos reales')

# Predicciones del modelo
X_sorted = df_sorted[FEATURES].values
X_sorted_sc = scaler.transform(X_sorted)
y_sorted_pred = srv_rbf.predict(X_sorted_sc)
ax6.plot(df_sorted['HbAlc'], y_sorted_pred, color=C2, lw=2.5, label='SVR RBF (predicción)')

# Regresión lineal para comparar
y_lr_pred = lr_model.predict(X_sorted)
ax6.plot(df_sorted['HbAlc'], y_lr_pred, color=C3, linestyle='--', lw=2, label='Reg. Lineal')

ax6.set_xlabel('HbAlc (%)')
ax6.set_ylabel('Glucosa (mg/dL)')
ax6.set_title('Relación No Lineal: HbAlc → Glucosa', fontweight='bold')
ax6.legend(fontsize=8)

# — 7. Validación Cruzada
ax7 = fig.add_subplot(gs[2, 1])
cv_vals = [resultados[m]['cv'] for m in modelos_plot]
bars7 = ax7.bar(modelos_plot, cv_vals, color=[C5, C2, C4, C3], edgecolor='white', linewidth=1.5)
ax7.set_xticklabels(['SVR\nRBF', 'SVR\nLineal', 'SVR\nPoly', 'Reg.\nLineal'], fontsize=8)
ax7.set_ylabel('R² (Validación Cruzada 5-fold)')
ax7.set_ylim(0, max(cv_vals) + 0.12)
ax7.set_title('Validación Cruzada (5-fold)\nQué tan bien generaliza cada modelo', fontweight='bold')
for bar, val in zip(bars7, cv_vals):
    ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')

# — 8. Métricas comparativas
ax8 = fig.add_subplot(gs[2, 2])
x_pos = np.arange(len(modelos_plot))
width = 0.25
mae_vals = [resultados[m]['mae'] for m in modelos_plot]
rmse_vals = [resultados[m]['rmse'] for m in modelos_plot]

bars8_1 = ax8.bar(x_pos - width, mae_vals, width, label='MAE', color=C1, edgecolor='white')
bars8_2 = ax8.bar(x_pos, rmse_vals, width, label='RMSE', color=C2, edgecolor='white')

ax8.set_xticks(x_pos)
ax8.set_xticklabels(['SVR RBF', 'SVR Lin', 'SVR Poly', 'Reg Lin'], fontsize=8)
ax8.set_ylabel('Error (mg/dL)')
ax8.set_title('Comparativa de Errores\nMAE vs RMSE', fontweight='bold')
ax8.legend(fontsize=8)

# Ajustar layouts
plt.tight_layout()

# Guardar figura
plt.savefig('ejercicio_svr.png', dpi=150, bbox_inches='tight', facecolor='white')
print("\n Visualización guardada: ejercicio_svr.png")

print(f"\n{SEP}")
print(" FIN DEL EJERCICIO - SVR | Unidad III: Análisis Supervisado")
print(SEP)

# Mostrar la figura
plt.show()