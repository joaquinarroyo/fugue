# Anotaciones de la relectura completa — 18/08/2026

Extraídas de `main.pdf` anotado por Joaquín tras releer el documento entero.
Las 67 quedaron aplicadas entre los commits `7192fb9` y `771d6a5`; el PDF
original con las marcas está en `thesis/doc/main-anotado-20260818_1933.pdf`,
fuera de git.


67 annotation(s).


## Page 2

- **[highlight]** _Joaquin Arroyo_
  > Resumen
  - 💬 revisar enteramente este resumen, numeros, afirmaciones, etc.
- **[highlight]** _Joaquin Arroyo_
  > Las métricas relevadas son: throughput agregado (mues- tras por segundo), tiempo total de ejecución, utilización de GPU, memoria pico en VRAM y energía consumida.
  - 💬 faltan metricas

## Page 8

- **[highlight]** _Joaquin Arroyo_
  > Un relevamiento reciente
  - 💬 de que año?
- **[highlight]** _Joaquin Arroyo_
  > Los ensambles combinan varias redes para mejorar la robustez de las predicciones
  - 💬 con distintas seeds, explicarlo a lo largo del doc. Y es mas, hacemos eso nosotros? Si no lo hacemos,a esta altura no hau problema igual, pero entiendoq ue viene x definicion de esa forma

## Page 9

- **[highlight]** _Joaquin Arroyo_
  > experimentos que cubre los tres tipos de carga más comu- nes —ensambles, validación cruzada y HPO— con modelos de tres rangos de tamaño (pequeño, mediano y grande
  - 💬 falta carga heterogenea? o quizas mejor decir 15 + 2 tomados del paper
- **[highlight]** _Joaquin Arroyo_
  > La evaluación independiente del enfoque de UnifiedNN sobre hardware equivalente al del trabajo original, contrastando los resultados obtenidos con los reportados por Taki et al. y con las estrategias basadas en procesos.
  - 💬 no entendi este punto
- **[highlight]** _Joaquin Arroyo_
  > —ensambles y validación cruzada
  - 💬 no falta HPO? Igual lo sacaria, se entiende cuando hablamos de homogeneo
- **[highlight]** _Joaquin Arroyo_
  > El código del marco de benchmarking, las definiciones de los experimentos y la implementa- ción del Modelo Unificado están disponibles en https://github.com/joaquinarroyo/Tesina, junto con los resultados en crudo de todas las corridas analizadas en el Capítulo 5.
  - 💬 quitar esto x ahora

## Page 10

- **[highlight]** _Joaquin Arroyo_
  > onviene precisar qué significa aquí aprovechamiento, porque el término admite dos lecturas y solo una es la que persigue este trabajo: se trata de completar más trabajo por hora de ace- lerador alquilada, no de elevar el porcentaje de tiempo en que la GPU figura como activa
  - 💬 a mi entender esto es obvio, no se si lo diria tan asi, igual lo mencionaria como objetivo principal
- **[highlight]** _Joaquin Arroyo_
  > Trabajos como HFTA [WYZ+21] proponen fusionar varios modelos en un único contexto para minimizar esa sobrecarga, aunque acoplan la implementación de los modelos y restringen la heterogeneidad de las cargas. Por otro lado, la cantidad de trabajos que caben en paralelo depende de forma no obvia del tamaño del modelo, del consumo de memoria por trabajo y de los recursos de CPU disponibles para la carga de datos.
  - 💬 porque mencionamos 2 veces a HFTA como ejemplo de fusion de modelos y no a UnifiedNN? No me parece mal, pero nombraria a ambas quizas.

## Page 11

- **[highlight]** _Joaquin Arroyo_
  > Definir un conjunto de experimentos y un esquema uniforme de métricas —tiempo total, rendimiento (muestras por segundo), utilización de GPU, memoria pico y energía— que permita comparar las estrategias en igualdad de condiciones
  - 💬 esto lo pondria 2do
- **[highlight]** _Joaquin Arroyo_
  > Desarrollar el Modelo Unificado a partir del enfoque descrito por UnifiedNN [TPM24] — cuyo código no fue publicado—, reproducir de forma independiente los resultados repor- tados por sus autores sobre hardware equivalente, evaluarlo de forma comparativa frente al resto de las estrategias y analizar mediante una ablación el aporte de sus componentes individuales.
  - 💬 Esto 3ro, luego lo demas

## Page 14

- **[highlight]** _Joaquin Arroyo_
  > Un aspecto de MPS que no abordan MISO ni MIGER es su modelo de fallos: dado que todos los clientes comparten un único contexto de cómputo, un error irrecuperable en cualquier cliente —una excepción de acceso a memoria no válida, un timeout de kernel— puede terminar forzo- samente todos los procesos activos. Esta fragilidad es aceptable en workloads de investigación supervisados, pero limita su adopción en entornos de producción multi-tenant sin supervisión continua.
  - 💬 porque mencionar esto? nosotros tampoco lo abordamos.
- **[highlight]** _Joaquin Arroyo_
  > Planificación y gestión de recursos
  - 💬 porque no mencioanmos ray aqui?

## Page 15

- **[highlight]** _Joaquin Arroyo_
  > que requieren un runtime intermediario especializado
  - 💬 que es lo que requieren?

## Page 17

- **[highlight]** _Joaquin Arroyo_
  > egundo, los experimentos se limitan a cargas heterogéneas;
  - 💬 esto x su enfoque cloud entiendo, revisar si amerita decirlo.

## Page 19

- **[highlight]** _Joaquin Arroyo_
  > Preliminares
  - 💬 Me parece bien tenerlo, pero creo que esta demasiado extenso y con secciones que no valen la pena, lo revisaria

## Page 33

- **[highlight]** _Joaquin Arroyo_
  > ACTIVE_
  - 💬 se pasa del margen derecho
- **[highlight]** _Joaquin Arroyo_
  > ⌊100/𝑘∗⌋ s proceso
  - 💬 porque fue necesraio este limite? habria que justificarlo

## Page 34

- **[highlight]** _Joaquin Arroyo_
  > Figura 4.1: Comparación entre lote fijo y ventana deslizante (𝑘∗
  - 💬 meter esta figura en el medio del texto, y achicar su descripcion

## Page 35

- **[highlight]** _Joaquin Arroyo_
  > Lifecycle de un trial en Ray Tune. Cuando se invoca tuner.fit(), Ray Tune genera las con-
  - 💬 demasiado tecnico, a nivel de codigo, no va.

## Page 36

- **[highlight]** _Joaquin Arroyo_
  > La Figura 4.2 resume los dos modos de operación de la estrategia.
  - 💬 subir figura al medio del texto, achicar descripcion, y suavizar ademas las flechas, con curva.

## Page 37

- **[highlight]** _Joaquin Arroyo_
  > cuarta
  - 💬 tercer. Revisa que este asi en todos lados, no hay 4 estrategias, hay un baseline naive y 3 mas.
- **[highlight]** _Joaquin Arroyo_
  > los operadores pueden fusionarse
  - 💬 esto no lo hacemos, seria como HFTA no? Quedo entiendo yo como posible trabajo futuro, combinando las 2 dimensiones.
- **[highlight]** _Joaquin Arroyo_
  > El paper original: UnifiedNN (Taki et al., 2024).
  - 💬 comentar aqui el enfoque cloud. Ademas, verificarlo vs el paper como unico enfoque pensado.
- **[highlight]** _Joaquin Arroyo_
  > (ii) el paper no menciona en ningún momento el uso de streams CUDA, por lo que los kernels de todos los sub-modelos se emiten al default stream y su ejecución no se solapa; (iii) el Model Separator recibe una copia del modelo híbrido completo cada vez que un sub-modelo termina su entrenamiento, con un overhead que crece con 𝐾; y (iv) el diseño asume la llega- da simultánea de múltiples solicitudes de entrenamiento —está pensado para un proveedor de nube— y no contempla el entrenamiento de un modelo individual. Las cuatro extensiones descritas a continuación abordan directamente (i), (ii) y (iii).
  - 💬 revisar estas afirmaciones
- **[highlight]** _Joaquin Arroyo_
  > Agrupación por homogeneidad. Los 𝐾jobs se clasifican en buckets según su homogeneidad
  - 💬 Esto arranca muy seco, sin explicar que dejamos de hablar del paper y comenzamos a hablar de la iplementacion, no te parece?

## Page 38

- **[highlight]** _Joaquin Arroyo_
  > Figura 4.3: Formación de buckets: jobs con distintos hiperparámetros pero misma arquitectura
  - 💬 Unificar colores de flechas, grosor de resaltado de contenedores.
- **[highlight]** _Joaquin Arroyo_
  > UnifiedNN fue concebido, las solicitudes llegan con arquitecturas distintas y cada bucket sería unitario, de mo- do que estas tres extensiones no habrían aportado nada en su contexto
  - 💬 al menos que, en ciertos casos, puedan llegar multiples solicitudes que puedan ser agrupadas bajo el esquema de bucket (raro, pero posible). Igual, no implementamos descarga de pesos pero estaria bueno mencionarlo, porque el caso se puede dar.
- **[highlight]** _Joaquin Arroyo_
  > vmap
  - 💬 de nuevo, muy seco aqui, en que momento comenszamos a hablar de las extensiones? hubo un choclo de texto en el medio

## Page 39

- **[highlight]** _Joaquin Arroyo_
  > , rama streams)
  - 💬 en ningun momento hasta aqui mencionamos ‘ramas’ asi que no lo diria, o lo explicaria antes de comenzar con las extensiones

## Page 40

- **[highlight]** _Joaquin Arroyo_
  > La extensión fused_loss (descrita a continuación) garantiza este invariante.
  - 💬 es asi? usar estilo italic sobre fused loss
- **[highlight]** _Joaquin Arroyo_
  > La incompatibilidad proviene de PyTorch,
  - 💬 agregar referencia

## Page 41

- **[highlight]** _Joaquin Arroyo_
  > Este invariante de forma estática es condición necesaria para la captura de CUDA Graphs en la rama compile
  - 💬 supusimos que era asi, pero no se cumplio segun el estudio de ablacion. Entendemos igualmente que si, pero no se, lo decimos igual?
- **[highlight]** _Joaquin Arroyo_
  > un único DataLoader alimenta a todos los sub-modelos del buc- ket.
  - 💬 menos en CV

## Page 42

- **[highlight]** _Joaquin Arroyo_
  > El propio paper reconoce que este esquema perjudica a los sub-modelos cortos cuando existe una gran disparidad en la duración de época entre sub-modelos
  - 💬 revisar esta afirmacion, y revisar tema schedulers en unifiednn, porque no recuerdo haber visto comparaciones entre ellos. rEALMENTE LOS USAN?
- **[highlight]** _Joaquin Arroyo_
  > y la pérdida fusionada
  - 💬 esto no es asi

## Page 43

- **[highlight]** _Joaquin Arroyo_
  > Nota sobre la comparación. El escenario objetivo de UnifiedNN [TPM24] son cargas heterogéneas en la nube (múltiples usuarios enviando arquitecturas y datasets distintos), mientras que esta tesina evalúa prin
  - 💬 nota redundante

## Page 44

- **[highlight]** _Joaquin Arroyo_
  > Las filas marcadas con (★) se- r. ñalan limitaciones de nuestra implementación respecto del paper.
  - 💬 quitar esto

## Page 45

- **[highlight]** _Joaquin Arroyo_
  > 4.7. Métricas de evaluación

## Page 46

- **[highlight]** _Joaquin Arroyo_
  > Los resultados de cada ejecución se persisten en archivos CSV que acumulan todos los ex- perimentos y sirven como fuente única de datos para los análisis del capítulo siguiente
  - 💬 quitar esto

## Page 48

- **[highlight]** _Joaquin Arroyo_
  > Los experimentos E16–E17,
  - 💬 falta indicar tambien los experimentos del otro grupo que repetimos para este estudio de ablacion en la L4.

## Page 49

- **[highlight]** _Joaquin Arroyo_
  > ¹Esta métrica —comúnmente denominada gpu_util— no equivale a la ocupación de SMs (SM occupancy): un valor de 80 % indica que la GPU estuvo ocupada el 80 % del tiempo, pero no cuántos SMs operaron en paralelo ni a qué fracción de su capacidad de cómputo. Una caracterización completa requeriría contadores de hardware de nivel profiler (e.g., ncu), lo que queda fuera del alcance de este trabajo.
  - 💬 mas que una nota no amerita un parrafo?

## Page 53

- **[highlight]** _Joaquin Arroyo_
  > Compartirlo no es una optimización que MPS o Ray hayan omitido, sino algo que su arquitectura vuelve imposi- ble: cada trabajo vive en un proceso distinto, con su propio espacio de direcciones, de modo que cada uno construye su DataLoader,
  - 💬 revisar esta afirmacion vs codigo, xq tenia entendido que algo habiamos hecho para compartir dataloaders.
- **[highlight]** _Joaquin Arroyo_
  > Con torch.compile
  - 💬 notar que en e10 hasta es mas rapido que sin compile
- **[highlight]** _Joaquin Arroyo_
  > E11). El Modelo Unificado rinde por debajo del baseline secuencial en E03 (0.70×): con solo 𝐾= 2 ResNet-50 no hay casi nada entre lo que repartir el costo de la vectorización, y el sobrecosto
  - 💬 aqui lo mismo que antes para E11

## Page 55

- **[highlight]** _Joaquin Arroyo_
  > onviene señalar que esta comparación no es del todo simétrica. Las configuraciones de Ray que ganan son las que podan, de modo que hacen menos trabajo que las demás estrategias, mientras que MPS, el Modelo Unificado y el propio FIFO entrenan todas las configuraciones hasta el final.
  - 💬 pero es valida, ya que es comparacion de estrategias al final, y los schedulers son base de ray

## Page 58

- **[highlight]** _Joaquin Arroyo_
  > Figura 5.3: Diferencia de accuracy contra la ejecución secuencial, en puntos porcentuales. La
  - 💬 achicar esta descripcion
- **[highlight]** _Joaquin Arroyo_
  > la banda se construye con 𝑛= 3
  - 💬 esto se menciona antes no? que e1 a e15 fue corrido 3 veces cada uno
- **[highlight]** _Joaquin Arroyo_
  > . No disponemos de una explicación mecanística para ellas; su magnitud es de uno a dos puntos y su signo es siempre negativo, lo que sugiere un efecto sistemático leve antes que ruido residual
  - 💬 no me parece algo sistematico si solo son 5 de 39, no te parece? hay algo que las relacione a las 5?
- **[highlight]** _Joaquin Arroyo_
  > La pérdida, en la Figura 5.4, ofrece una verificación independiente y más sensible. La accu-
  - 💬 no me termina de quedar clara esta seccion de loss

## Page 59

- **[highlight]** _Joaquin Arroyo_
  > Que esa igualdad exacta aparezca solo aquí no responde a que la tarea sea más fácil, sino
  - 💬 no explicaria tanto realmente aqui, menos verbose

## Page 60

- **[highlight]** _Joaquin Arroyo_
  > Figura 5.5: Eficiencia energética (samples/J) por estrategia y experimento. Valores más altos
  - 💬 dejar figura entre el texto, no aqui arriba luego del titulo

## Page 66

- **[highlight]** _Joaquin Arroyo_
  > E06
  - 💬 E11 me parece mas significativo no?
- **[highlight]** _Joaquin Arroyo_
  > Una métrica que empeora cuando el resultado mejora no sirve para ordenar estrategias
  - 💬 no entendi, nos referimos al % de uso?

## Page 68

- **[highlight]** _Joaquin Arroyo_
  > Figura 5.12: Configuraciones del estudio de ablación del Modelo Unificado. Las dos ramas son
  - 💬 quizas esta figura conviene ser mostrada en la descripcion del modelo unificado, y referenciada aqui?

## Page 72

- **[highlight]** _Joaquin Arroyo_
  > El efecto de torch.compile depende mucho más de la estrategia de concurrencia que del
  - 💬 ya fue mencionado arriba, amerita una seccion aparte?

## Page 73

- **[highlight]** _Joaquin Arroyo_
  > Tabla 5.6: Síntesis por estrategia sobre E01–E15, sin torch.compile y con Ray bajo FIFO. Me-
  - 💬 achicar descripcion

## Page 74

- **[highlight]** _Joaquin Arroyo_
  > Figura 5.14: Costo en memoria frente a costo en energía, ambos relativos al baseline secuencial de
  - 💬 achicar descripcion

## Page 75

- **[highlight]** _Joaquin Arroyo_
  > que es la línea de trabajo futuro que lo vuelve utilizable, porque hoy vive dentro de este banco de experimentos
  - 💬 te parece bien mencionar esto en una tesina?
- **[highlight]** _Joaquin Arroyo_
  > MPS regala transparencia total: no hay que tocar una línea del código de entrenamiento.
  - 💬 yo tuve que adaptar el codigo igual, no es tan asi. Revisamos? Quizas lo mio fue propio del framework de benchmark
- **[highlight]** _Joaquin Arroyo_
  > Modelos pequeños con 𝐾grande. El Modelo Unificado es la estrategia dominante en en-
  - 💬 de aqui para abajo noto redundancia de secciones previas, revisa

## Page 77

- **[highlight]** _Joaquin Arroyo_
  > seq
  - 💬 quitar estas notas asi, ‘seq’, ‘mp’, etc.
- **[highlight]** _Joaquin Arroyo_
  > Modelos pequeños. El Modelo Unificado es la estrategia dominante en cargas con modelos
  - 💬 lo mismo aqui, redundancia. Igual creo que esta bien. pero siento redundancia a lo largo de todo el documento.

## Page 79

- **[highlight]** _Joaquin Arroyo_
  > 3. Reproducción independiente de UnifiedNN. Se implementó de forma independiente el Mo-
  - 💬 Agregaria ademas, que la implementacion propia extiende el dominio del paper original, y que permite seguir mejorandola

## Page 80

- **[highlight]** _Joaquin Arroyo_
  > Trabajo futuro

## Page 83

- **[highlight]** _Joaquin Arroyo_
  > Publicaciones
  - 💬 quitar esto x ahora
