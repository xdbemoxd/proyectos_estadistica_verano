import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, norm

# Configuración general
SEMILLA = 42
cantidad_simulaciones = 10000
generador_aleatorio = np.random.default_rng(seed=SEMILLA)

valores_p = [0.02, 0.10, 0.50]
tamanos_muestra = [25, 100, 500]

# Diccionario para guardar los errores y graficarlos en el Punto 4
errores_por_p = {
    probabilidad_p: {"sin_correccion": [], "con_correccion": []}
    for probabilidad_p in valores_p
}

# Encabezado de la tabla (Punto 3)
print("=== TABLA DE PROBABILIDADES, ERRORES ABSOLUTOS Y CRITERIO §7.5 ===")
encabezado = (
    f"{'p':>5} | {'n':>4} | {'k':>4} | {'Exacta':>8} | {'Sin CC':>8} | "
    f"{'Con CC':>8} | {'Simulada':>8} | {'Err Sin CC':>10} | {'Err Con CC':>10} | {'Cumple §7.5':>11}"
)
print(encabezado)
print("-" * len(encabezado))

# 1, 2 y 3. Doble ciclo sobre p y n
for probabilidad_p in valores_p:
    for tamano_muestra in tamanos_muestra:
        # Media y desviación estándar de Bin(n, p)
        media_binomial = tamano_muestra * probabilidad_p
        desviacion_binomial = np.sqrt(tamano_muestra * probabilidad_p * (1 - probabilidad_p))

        # 1. Umbral k = ceil(np + sqrt(np(1-p)))
        umbral_k = int(np.ceil(media_binomial + desviacion_binomial))

        # 2. Las cuatro probabilidades de P(Y >= k)
        probabilidad_exacta = binom.sf(umbral_k - 1, tamano_muestra, probabilidad_p)
        probabilidad_normal_sin_cc = norm.sf(umbral_k, loc=media_binomial, scale=desviacion_binomial)
        probabilidad_normal_con_cc = norm.sf(umbral_k - 0.5, loc=media_binomial, scale=desviacion_binomial)

        muestras_binomiales = binom.rvs(
            tamano_muestra,
            probabilidad_p,
            size=cantidad_simulaciones,
            random_state=generador_aleatorio
        )
        probabilidad_simulada = np.mean(muestras_binomiales >= umbral_k)

        # 3. Errores absolutos respecto de la exacta
        error_absoluto_sin_cc = abs(probabilidad_normal_sin_cc - probabilidad_exacta)
        error_absoluto_con_cc = abs(probabilidad_normal_con_cc - probabilidad_exacta)

        # Criterio de Wackerly §7.5: n > 9 * max(p, 1-p) / min(p, 1-p)
        umbral_criterio = 9 * max(probabilidad_p, 1 - probabilidad_p) / min(probabilidad_p, 1 - probabilidad_p)
        cumple_criterio = tamano_muestra > umbral_criterio

        # Guardar errores para el gráfico del Punto 4
        errores_por_p[probabilidad_p]["sin_correccion"].append(error_absoluto_sin_cc)
        errores_por_p[probabilidad_p]["con_correccion"].append(error_absoluto_con_cc)

        # Imprimir fila de la tabla
        print(
            f"{probabilidad_p:5.2f} | {tamano_muestra:4d} | {umbral_k:4d} | "
            f"{probabilidad_exacta:8.5f} | {probabilidad_normal_sin_cc:8.5f} | "
            f"{probabilidad_normal_con_cc:8.5f} | {probabilidad_simulada:8.5f} | "
            f"{error_absoluto_sin_cc:10.5f} | {error_absoluto_con_cc:10.5f} | "
            f"{str(cumple_criterio):>11}"
        )

# 5. Diseño del tamaño de muestra n para media normal (sigma = 20, d = 4, prob >= 0.95)
desviacion_diseno = 20
tolerancia_d = 4
nivel_confianza = 0.95
cuantil_z = norm.ppf(0.5 + nivel_confianza / 2)  # ~1.95996

tamano_muestra_disenado = int(np.ceil((cuantil_z * desviacion_diseno / tolerancia_d) ** 2))

# Comprobación por simulación usando una media arbitraria (ej. mu = 100)
media_real_prueba = 100
muestras_verificacion = norm.rvs(
    loc=media_real_prueba,
    scale=desviacion_diseno,
    size=(cantidad_simulaciones, tamano_muestra_disenado),
    random_state=generador_aleatorio
)
medias_verificacion = muestras_verificacion.mean(axis=1)
proporcion_dentro_tolerancia = np.mean(np.abs(medias_verificacion - media_real_prueba) <= tolerancia_d)
probabilidad_teorica_con_n = 1 - 2 * norm.sf(
    tolerancia_d / (desviacion_diseno / np.sqrt(tamano_muestra_disenado))
)

print("\n=== PUNTO 5: DISEÑO Y COMPROBACIÓN DE n ===")
print(f"Cuantil z (0.975)             : {cuantil_z:.5f}")
print(f"Tamaño de muestra diseñado (n): {tamano_muestra_disenado}")
print(f"P(|Y_bar - mu| <= 4) teórica  : {probabilidad_teorica_con_n:.5f}")
print(f"P(|Y_bar - mu| <= 4) simulada : {proporcion_dentro_tolerancia:.5f}")


figura_errores, ejes_errores = plt.subplots(1, 3, figsize=(15, 4.5))
figura_errores.suptitle("Error absoluto de la aproximación normal respecto a la Binomial exacta", fontsize=13)

for indice, probabilidad_p in enumerate(valores_p):
    eje_actual = ejes_errores[indice]
    eje_actual.plot(
        tamanos_muestra,
        errores_por_p[probabilidad_p]["sin_correccion"],
        marker="o", linewidth=2, color="crimson", label="Sin corrección"
    )
    eje_actual.plot(
        tamanos_muestra,
        errores_por_p[probabilidad_p]["con_correccion"],
        marker="s", linewidth=2, color="steelblue", label="Con corrección (-0.5)"
    )
    eje_actual.set_title(f"p = {probabilidad_p}")
    eje_actual.set_xlabel("Tamaño de muestra (n)")
    eje_actual.set_ylabel("Error absoluto")
    eje_actual.set_xticks(tamanos_muestra)
    eje_actual.grid(True, linestyle="--", alpha=0.5)
    eje_actual.legend()

plt.tight_layout()
plt.show()
