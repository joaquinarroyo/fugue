---
name: latex-tables
description: >
  Guía de estética y buenas prácticas para crear tablas profesionales en LaTeX
  siguiendo el estándar académico de Markus Püschel (CMU) y el paquete booktabs.
  Usar este skill cuando el usuario quiera crear, mejorar o formatear tablas en
  LaTeX para papers, tesis o reportes técnicos. Activar también cuando el usuario
  mencione: "tabla en LaTeX", "booktabs", "tabla para paper/tesis", "cómo hacer
  tablas lindas/bonitas/profesionales en LaTeX", o cuando pregunte por formato
  de tablas académicas. Si el usuario tiene una tabla fea o con líneas verticales,
  usar este skill para corregirla.
---

# LaTeX Tables — Estética Académica

Basado en *"Small Guide to Making Nice Tables"* de Markus Püschel (CMU) y el paquete `booktabs`.

---

## Reglas de Oro (siempre aplicar)

1. **Sin líneas verticales** — nunca usar `|` en el especificador de columnas.
2. **Solo 3 líneas horizontales**: `\toprule`, `\midrule`, `\bottomrule`. Nada más.
3. **Sin dobles líneas horizontales**.
4. **Espacio entre filas**: usar `\renewcommand{\arraystretch}{1.3}`.
5. **Sin padding en los bordes**: usar `@{}` al inicio y fin del especificador.
6. **Alinear texto a la izquierda**, números a la derecha.

---

## Por qué eliminar líneas verticales

Las líneas verticales son el error más común y más dañino visualmente. La razón:

- **El ojo ya sigue columnas solo**: la alineación espacial es suficiente guía. Las líneas verticales agregan ruido sin agregar información.
- **Generan "efecto jaula"**: la tabla parece un formulario burocrático, no un resultado científico.
- **El Chicago Manual of Style** las desaconseja explícitamente: solo en tablas excepcionalmente largas o complejas donde la comprensión lo requiera.
- La misma lógica aplica a las **líneas horizontales internas** entre filas de datos: rompen el flujo de lectura y hacen la tabla densa. `\midrule` solo va después del encabezado.

> Si sentís la necesidad de agregar una línea vertical o un `\hline` extra, probablemente el problema real es que la tabla tiene demasiadas columnas o le falta espaciado — resolvé eso en lugar de agregar líneas.

**Separación entre grupos sin líneas verticales:**

Usar `\phantom{x}` para una columna vacía de separación, o `\addlinespace` para espacio extra entre filas:

```latex
% Separar grupos de filas con espacio
\midrule
Grupo A  & 0.07 & 0.16 \\
         & 0.04 & 0.09 \\
\addlinespace
Grupo B  & 0.36 & 0.71 \\
         & 0.21 & 0.44 \\
\bottomrule
```

---

## Setup mínimo obligatorio

```latex
\usepackage{booktabs}
\renewcommand{\arraystretch}{1.3}
```

---

## Comandos de `booktabs`

| Comando | Efecto |
|---|---|
| `\toprule` | Línea superior (más gruesa) |
| `\midrule` | Separador encabezado/cuerpo |
| `\bottomrule` | Línea inferior (más gruesa) |
| `\cmidrule{m-n}` | Línea parcial de columna `m` a `n` |

---

## Template base

```latex
\begin{table}[ht]
    \centering
    \renewcommand{\arraystretch}{1.3}
    \begin{tabular}{@{}lrr@{}}
        \toprule
        Método       & Tiempo (ms) & Precisión (\%) \\
        \midrule
        Baseline     & 120         & 82.4 \\
        Optimizado   & 48          & 83.0 \\
        \bottomrule
    \end{tabular}
    \caption{Descripción de la tabla.}
    \label{tab:id}
\end{table}
```

---

## Tablas con jerarquía de columnas

Cuando hay grupos de columnas, usar `\multicolumn` + `\cmidrule`:

```latex
\begin{tabular}{@{}lrrcrrr@{}}
    \toprule
    & \multicolumn{2}{c}{Config A} & \phantom{x} & \multicolumn{3}{c}{Config B} \\
    \cmidrule{2-3} \cmidrule{5-7}
    Método & $t=0$ & $t=1$ && $t=0$ & $t=1$ & $t=2$ \\
    \midrule
    Pipeline  & 0.07 & 0.16 && 0.36 & 0.71 & 3.18 \\
    Paralelo  & 0.04 & 0.09 && 0.21 & 0.44 & 1.92 \\
    \bottomrule
\end{tabular}
```

> Tip: `\phantom{x}` agrega separación visual entre grupos sin línea vertical.

---

## Especificadores de columna

| Especificador | Cuándo usarlo |
|---|---|
| `l` | Texto, etiquetas (default si hay duda) |
| `r` | Números (alinea decimales) |
| `c` | Encabezados cortos |
| `p{ancho}` | Texto largo que necesita wrap |
| `@{}` al inicio/fin | Eliminar padding lateral |

---

## Workflow: transformar una tabla "fea" en una "linda"

Cuando el usuario tenga una tabla existente, seguir estos pasos:

1. **Identificar problemas**: líneas verticales, `\hline` excesivos, padding de bordes, falta de espacio entre filas.
2. **Eliminar** todos los `|` del especificador y todos los `\hline`.
3. **Reemplazar** con `\toprule`, `\midrule`, `\bottomrule`.
4. **Agregar** `@{}` en los extremos del especificador.
5. **Agregar** `\renewcommand{\arraystretch}{1.3}` antes del entorno.
6. **Ajustar** alineación de columnas según el tipo de dato.

### Ejemplo antes/después

**Antes (feo):**
```latex
\begin{tabular}{|l|r|r|}
\hline
Método & Tiempo & Precisión \\
\hline
Baseline & 120 & 82.4 \\
\hline
Optimizado & 48 & 83.0 \\
\hline
\end{tabular}
```

**Después (lindo):**
```latex
\renewcommand{\arraystretch}{1.3}
\begin{tabular}{@{}lrr@{}}
    \toprule
    Método     & Tiempo (ms) & Precisión (\%) \\
    \midrule
    Baseline   & 120         & 82.4 \\
    Optimizado & 48          & 83.0 \\
    \bottomrule
\end{tabular}
```

---

## Uso de color en tablas

El color es una herramienta válida pero debe usarse con criterio. La referencia de Püschel toma ejemplos de *The Economist*, donde el gris suave aparece como separador en tablas densas.

### Cuándo usar color

| Situación | Recomendación |
|---|---|
| Tabla simple (≤6 filas) | No usar color |
| Tabla densa con muchas filas | Gris muy suave en filas alternas |
| Grupos de filas diferenciados | Fondo gris suave en encabezado de grupo |
| Destacar el mejor resultado | Negrita (`\textbf`) preferible al color |
| Paper en blanco y negro | Nunca usar color |

### Reglas si se usa color

1. **Solo grises muy suaves** — nada de colores saturados. El lector no debe notar el color, solo sentir que es más fácil de leer.
2. **Consistencia**: mismo color para el mismo tipo de elemento en toda la tabla y el documento.
3. **Nunca en el texto de las celdas** — solo en el fondo de filas o encabezados.
4. **Verificar que funcione en escala de grises** — muchos papers se imprimen o se leen en PDF en blanco y negro.

### Implementación con `xcolor` y `colortbl`

```latex
\usepackage[table]{xcolor}   % incluye colortbl automáticamente

% Definir un gris suave personalizado
\definecolor{grissuave}{gray}{0.93}

\begin{tabular}{@{}lrr@{}}
    \toprule
    \rowcolor{grissuave}
    Método & Tiempo (ms) & Precisión (\%) \\
    \midrule
    Baseline   & 120 & 82.4 \\
    Optimizado & 48  & 83.0 \\
    \bottomrule
\end{tabular}
```

**Filas alternas (zebra striping):**

```latex
\usepackage[table]{xcolor}

% Activar alternancia automática antes del tabular
\rowcolors{2}{grissuave}{white}

\begin{tabular}{@{}lrr@{}}
    \toprule
    Método & Tiempo (ms) & Precisión (\%) \\
    \midrule
    SGD    & 450 & 78.2 \\
    Adam   & 310 & 83.1 \\
    AdamW  & 295 & 84.5 \\
    RMSProp & 380 & 81.0 \\
    \bottomrule
\end{tabular}
```

> ⚠️ `\rowcolors` puede interferir con `\toprule`/`\bottomrule`. Si hay problemas, aplicar `\rowcolor` manualmente fila por fila.

### Alternativa sin color: `\textbf` para destacar

Para destacar el mejor resultado sin depender del color:

```latex
\textbf{AdamW} & \textbf{295} & \textbf{84.5} \\
```

---

## Buenas prácticas adicionales

- El **caption va arriba** de la tabla (convención académica).
- Siempre incluir `\label{tab:nombre}` para referenciar con `\ref{tab:nombre}`.
- El **título puede incluir la unidad** de medida para evitar repetirla en cada celda.

---

## Checklist final

- [ ] Sin líneas verticales (`|`)
- [ ] Solo `\toprule`, `\midrule`, `\bottomrule`
- [ ] `\renewcommand{\arraystretch}{1.3}` activo
- [ ] Bordes sin padding (`@{}`)
- [ ] Números alineados a la derecha
- [ ] Caption encima con `\label`
- [ ] `\usepackage{booktabs}` en el preámbulo

---

*Fuente: Markus Püschel — "Small Guide to Making Nice Tables", CMU.*  
*PDF: https://people.inf.ethz.ch/markusp/teaching/guides/guide-tables.pdf*