# Laboratorio Electoral: Comparación de Dos Varianzas Poblacionales ($\sigma_A^2 / \sigma_B^2$)

Aplicativo interactivo preparado para **Joaquín** (`2026-12-24`) sobre la **comparación de dos varianzas poblacionales independientes** mediante el estadístico **$F$ de Fisher-Snedecor** ($F_{\text{obs}} = s_A^2 / s_B^2$) y el **intervalo de confianza para el cociente de varianzas** ($\sigma_A^2 / \sigma_B^2$), en el contexto de un censo de 100 000 votantes (50 000 califican al Candidato A y 50 000 al Candidato B en escala de 0 a 10).

- **GitHub Pages:** https://ng057830.github.io/comparacion_varianzas_joaquin/
- **Características:**
  - Cociente real de varianzas oculto (`🔒`) hasta verificar la primera muestra.
  - Simulación de muestras independientes de tamaño configurable ($n_A, n_B$, por defecto `11` como en clase), con lotes secuenciales (`+5` y `+20`).
  - Intervalo de confianza bilateral y unilateral para $\sigma_A^2 / \sigma_B^2$, contraste de hipótesis $F$ con valor-$p$ exacto y diferencia $s_A^2 - s_B^2$.
  - Gráfica analítica de la distribución $F(\nu_1, \nu_2)$ con **ampliación de la cola derecha** para distinguir $F_{\text{crit}}$ y $F_{\text{obs}}$.
  - Calculadora interactiva precargada con el ejercicio de clase ($n_A=11, s_A=2; n_B=11, s_B=1$).
  - Visualización de la población real (histogramas de calificaciones 0–10 de A vs B).
