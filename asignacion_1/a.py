from scipy.stats import norm, expon, gamma
import numpy as np
import matplotlib.pyplot as plt

SEMILLA = 42    # random_state
TAMANO_MUESTRA = [ 5, 25, 100 ]
B = 10000

#Simulacion de la normal
media = 100    # loc
desviacion = 20  # scale

media_exponencial = 100

probabilidad_normal_teorica = norm.sf(2)
print(f"Referencia teórica 1 - Phi(2): {probabilidad_normal_teorica:.5f}\n")

resultados_simulacion = {"Normal": {}, "Exponencial": {}}

for n in TAMANO_MUESTRA:
    # Población Normal: N(100, 20^2) -> NO se filtran los valores negativos
    muestras_normal= norm.rvs(
        loc=media,
        scale=desviacion,
        size=(B, n),
        random_state=SEMILLA
    )

    medias_muestrales_normal = muestras_normal.mean(axis=1)
    error_estandar_teorico_normal = desviacion / np.sqrt(n)
    error_estandar_empirico_normal = medias_muestrales_normal.std(ddof=1)
    estadistico_estandarizado_normal = ( medias_muestrales_normal - media ) / error_estandar_teorico_normal

    probabilidad_simulada_normal = np.mean(estadistico_estandarizado_normal > 2)

    resultados_simulacion["Normal"][n] = {
        "medias_muestrales": medias_muestrales_normal,
        "estadistico_estandarizado": estadistico_estandarizado_normal,
        "error_estandar_teorico": error_estandar_teorico_normal
    }

    # Población Exponencial
    muestras_exponencial = expon.rvs(
        scale=media_exponencial,
        size=(B, n),
        random_state=SEMILLA
    )

    medias_muestrales_exponencial = muestras_exponencial.mean(axis=1)
    error_estandar_teorico_exponencial = media_exponencial / np.sqrt(n)
    error_estandar_empirico_exponencial = medias_muestrales_exponencial.std(ddof=1)
    estadistico_estandarizado_exponencial = ( medias_muestrales_exponencial - media_exponencial ) / error_estandar_teorico_exponencial

    probabilidad_simulada_exponencial = np.mean(estadistico_estandarizado_exponencial > 2)

    umbral_suma_exponencial = media_exponencial * ( n + 2 * np.sqrt( n ) )
    probabilidad_gamma_exacta_exponencial = gamma.sf(
        umbral_suma_exponencial,
        a=n,
        scale=media_exponencial
    )

    resultados_simulacion["Exponencial"][n] = {
        "medias_muestrales": medias_muestrales_exponencial,
        "estadistico_estandarizado": estadistico_estandarizado_exponencial,
        "error_estandar_teorico": error_estandar_teorico_exponencial
    }

    print(f"=== Tamaño de muestra = {n} ===")
    print(
        f"  [Normal]      Promedio medias: {medias_muestrales_normal.mean():.2f} | "
        f"Error estándar teórico: {error_estandar_teorico_normal:.3f} | "
        f"Error estándar empírico: {error_estandar_empirico_normal:.3f} | "
        f"P(U > 2) simulada: {probabilidad_simulada_normal:.5f}"
    )

    print(
        f"  [Exponencial] Promedio medias: {medias_muestrales_exponencial.mean():.2f} | "
        f"Error estándar teórico: {error_estandar_teorico_exponencial:.3f} | "
        f"Error estándar empírico: {error_estandar_empirico_exponencial:.3f} | "
        f"P(U > 2) simulada: {probabilidad_simulada_exponencial:.5f} | "
        f"Gamma exacta: {probabilidad_gamma_exacta_exponencial:.5f}\n"
    )

def graficar_poblacion(nombre_poblacion, media_poblacional):
    figura, ejes = plt.subplots(2, 3, figsize=(15, 8))
    figura.suptitle(
        f"Población {nombre_poblacion} (Simulaciones = {B})",
        fontsize=14
    )

    for indice_columna, tamano_muestra in enumerate(TAMANO_MUESTRA):
        datos_actuales = resultados_simulacion[nombre_poblacion][tamano_muestra]
        medias_muestrales = datos_actuales["medias_muestrales"]
        estadistico_estandarizado = datos_actuales["estadistico_estandarizado"]
        error_estandar_teorico = datos_actuales["error_estandar_teorico"]

        # Fila superior: Histograma de medias muestrales + Normal teórica
        eje_medias = ejes[0, indice_columna]
        eje_medias.hist(
            medias_muestrales, bins=50, density=True,
            alpha=0.6, color="steelblue", edgecolor="white"
        )
        valores_eje_x_medias = np.linspace(
            medias_muestrales.min(), medias_muestrales.max(), 300
        )
        eje_medias.plot(
            valores_eje_x_medias,
            norm.pdf(valores_eje_x_medias, loc=media_poblacional, scale=error_estandar_teorico),
            "r-", linewidth=2, label="Normal teórica"
        )
        eje_medias.set_title(f"Media muestral (n = {tamano_muestra})")
        eje_medias.legend()

        # Fila inferior: Histograma de U_n + Normal(0, 1)
        eje_estandarizado = ejes[1, indice_columna]
        eje_estandarizado.hist(
            estadistico_estandarizado, bins=50, density=True,
            alpha=0.6, color="seagreen", edgecolor="white"
        )
        valores_eje_x_estandarizado = np.linspace(-4, 5, 300)
        eje_estandarizado.plot(
            valores_eje_x_estandarizado,
            norm.pdf(valores_eje_x_estandarizado, loc=0, scale=1),
            "r-", linewidth=2, label="Normal(0, 1)"
        )
        eje_estandarizado.set_title(f"Estadístico U_n (n = {tamano_muestra})")
        eje_estandarizado.legend()

    plt.tight_layout()
    plt.show()

graficar_poblacion("Normal", media)
graficar_poblacion("Exponencial", media_exponencial)