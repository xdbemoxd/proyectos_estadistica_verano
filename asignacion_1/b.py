import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2, t, f

# Configuración general
SEMILLA = 42
cantidad_simulaciones = 10000
generador_aleatorio = np.random.default_rng(seed=SEMILLA)

# Parámetros de la Población A
media_poblacional_A = 100
desviacion_estandar_A = 20
tamano_muestra_A = 10
grados_libertad_A = tamano_muestra_A - 1  # 9

# Parámetros de la Población B
media_poblacional_B = 104
desviacion_estandar_B = 15
tamano_muestra_B = 15
grados_libertad_B = tamano_muestra_B - 1  # 14

# 1. Generar muestras sintéticas independientes (matrices B x n)
muestras_A = norm.rvs(
    loc=media_poblacional_A,
    scale=desviacion_estandar_A,
    size=(cantidad_simulaciones, tamano_muestra_A),
    random_state=generador_aleatorio
)
muestras_B = norm.rvs(
    loc=media_poblacional_B,
    scale=desviacion_estandar_B,
    size=(cantidad_simulaciones, tamano_muestra_B),
    random_state=generador_aleatorio
)

# Calcular medias muestrales y varianzas muestrales (ddof=1 es obligatorio para S^2)
medias_muestrales_A = muestras_A.mean(axis=1)
varianzas_muestrales_A = muestras_A.var(axis=1, ddof=1)

medias_muestrales_B = muestras_B.mean(axis=1)
varianzas_muestrales_B = muestras_B.var(axis=1, ddof=1)

# 2. Construir los tres pivotes: Q, T y F
pivote_Q = grados_libertad_A * varianzas_muestrales_A / (desviacion_estandar_A ** 2)
pivote_T = (medias_muestrales_A - media_poblacional_A) / (
    np.sqrt(varianzas_muestrales_A) / np.sqrt(tamano_muestra_A)
)
pivote_F = (varianzas_muestrales_A / (desviacion_estandar_A ** 2)) / (
    varianzas_muestrales_B / (desviacion_estandar_B ** 2)
)

# 3. Comparación de cuantiles de orden 0.95 (empíricos vs teóricos)
cuantil_empirico_Q = np.quantile(pivote_Q, 0.95)
cuantil_teorico_Q = chi2.ppf(0.95, df=grados_libertad_A)

cuantil_empirico_T = np.quantile(pivote_T, 0.95)
cuantil_teorico_T = t.ppf(0.95, df=grados_libertad_A)

cuantil_empirico_F = np.quantile(pivote_F, 0.95)
cuantil_teorico_F = f.ppf(0.95, dfn=grados_libertad_A, dfd=grados_libertad_B)

print("=== COMPARACIÓN DE CUANTILES 0.95 ===")
print(f"Q (Chi^2_9)  -> Empírico: {cuantil_empirico_Q:.4f} | Teórico: {cuantil_teorico_Q:.4f}")
print(f"T (t_9)      -> Empírico: {cuantil_empirico_T:.4f} | Teórico: {cuantil_teorico_T:.4f}")
print(f"F (F_9,14)   -> Empírico: {cuantil_empirico_F:.4f} | Teórico: {cuantil_teorico_F:.4f}\n")

# 4. Correlación empírica entre la media muestral A y la varianza muestral A
correlacion_media_varianza_A = np.corrcoef(medias_muestrales_A, varianzas_muestrales_A)[0, 1]
print("=== CORRELACIÓN EMPÍRICA ===")
print(f"Correlación de Pearson entre Y_bar_A y S_A^2: {correlacion_media_varianza_A:.5f}\n")

# 5. Diferencia D = Y_bar_A - Y_bar_B y probabilidad P(D > 0)
diferencia_medias = medias_muestrales_A - medias_muestrales_B

media_teorica_diferencia = media_poblacional_A - media_poblacional_B  # -4
varianza_teorica_diferencia = (
    (desviacion_estandar_A ** 2) / tamano_muestra_A
    + (desviacion_estandar_B ** 2) / tamano_muestra_B
)  # 40 + 15 = 55
desviacion_teorica_diferencia = np.sqrt(varianza_teorica_diferencia)

probabilidad_D_mayor_cero_simulada = np.mean(diferencia_medias > 0)
probabilidad_D_mayor_cero_teorica = norm.sf(
    0, loc=media_teorica_diferencia, scale=desviacion_teorica_diferencia
)

print("=== DIFERENCIA D = Y_bar_A - Y_bar_B ===")
print(f"Media teórica: {media_teorica_diferencia} | Varianza teórica: {varianza_teorica_diferencia}")
print(f"P(D > 0) simulada: {probabilidad_D_mayor_cero_simulada:.5f}")
print(f"P(D > 0) teórica : {probabilidad_D_mayor_cero_teorica:.5f}")


# --- Figura 1: Histogramas de los tres pivotes (Punto 3) ---
figura_pivotes, ejes_pivotes = plt.subplots(1, 3, figsize=(16, 5))
figura_pivotes.suptitle(f"Distribución de los pivotes (B = {cantidad_simulaciones})", fontsize=14)

# Pivote Q vs Chi-cuadrada(9)
eje_Q = ejes_pivotes[0]
eje_Q.hist(pivote_Q, bins=50, range=(0, 30), density=True, alpha=0.6, color="steelblue", edgecolor="white")
valores_x_Q = np.linspace(0, 30, 300)
eje_Q.plot(valores_x_Q, chi2.pdf(valores_x_Q, df=grados_libertad_A), "r-", linewidth=2, label=r"$\chi^2_9$ teórica")
eje_Q.set_title("Pivote Q")
eje_Q.legend()

# Pivote T vs t-Student(9)
eje_T = ejes_pivotes[1]
eje_T.hist(pivote_T, bins=50, range=(-5, 5), density=True, alpha=0.6, color="seagreen", edgecolor="white")
valores_x_T = np.linspace(-5, 5, 300)
eje_T.plot(valores_x_T, t.pdf(valores_x_T, df=grados_libertad_A), "r-", linewidth=2, label=r"$t_9$ teórica")
eje_T.set_title("Pivote T")
eje_T.legend()

# Pivote F vs F(9, 14)
eje_F = ejes_pivotes[2]
eje_F.hist(pivote_F, bins=50, range=(0, 5), density=True, alpha=0.6, color="darkorange", edgecolor="white")
valores_x_F = np.linspace(0, 5, 300)
eje_F.plot(
    valores_x_F,
    f.pdf(valores_x_F, dfn=grados_libertad_A, dfd=grados_libertad_B),
    "r-", linewidth=2, label=r"$F_{9,14}$ teórica"
)
eje_F.set_title("Pivote F")
eje_F.legend()

plt.tight_layout()
plt.show()

# --- Figura 2: Dispersión Y_bar_A vs S_A^2 (Punto 4) y Histograma de D (Punto 5) ---
figura_extra, ejes_extra = plt.subplots(1, 2, figsize=(13, 5))

# Dispersión para apoyar la explicación del Punto 4
eje_dispersion = ejes_extra[0]
eje_dispersion.scatter(medias_muestrales_A, varianzas_muestrales_A, alpha=0.2, s=10, color="purple")
eje_dispersion.set_title(f"Dispersión $\\bar{{Y}}_A$ vs $S_A^2$ (r = {correlacion_media_varianza_A:.4f})")
eje_dispersion.set_xlabel("Media muestral ($\\bar{Y}_A$)")
eje_dispersion.set_ylabel("Varianza muestral ($S_A^2$)")

# Histograma de D = Y_bar_A - Y_bar_B vs Normal(-4, 55) (Punto 5)
eje_D = ejes_extra[1]
eje_D.hist(diferencia_medias, bins=50, density=True, alpha=0.6, color="teal", edgecolor="white")
valores_x_D = np.linspace(diferencia_medias.min(), diferencia_medias.max(), 300)
eje_D.plot(
    valores_x_D,
    norm.pdf(valores_x_D, loc=media_teorica_diferencia, scale=desviacion_teorica_diferencia),
    "r-", linewidth=2, label=r"$N(-4, 55)$ teórica"
)
eje_D.axvline(0, color="black", linestyle="--", linewidth=1.5, label="D = 0")
eje_D.set_title(r"Distribución de $D = \bar{Y}_A - \bar{Y}_B$")
eje_D.legend()

plt.tight_layout()
plt.show()
