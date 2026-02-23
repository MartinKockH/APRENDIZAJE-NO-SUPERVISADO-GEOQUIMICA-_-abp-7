
1: Fundamentos del Aprendizaje No Supervisado
Introducción Teórica
El aprendizaje no supervisado explora datos sin etiquetas previas para identificar patrones intrínsecos, como agrupaciones o simplificaciones dimensionales. A diferencia del supervisado, que entrena con inputs/outputs etiquetados para predecir (ej. leyes Cu vs litología conocida), aquí no hay guía externa, lo que lo hace ideal para datos exploratorios como geoquímica superficial sin clasificación previa.
Principales Tareas Aprendizaje No Supervisado
Detecta estructuras ocultas en datasets complejos:
Agrupación de observaciones similares.
Reducción de variables para visualización.
Extracción de reglas asociativas entre features.
Clasificación de Técnicas
Tipo
Descripción Principal
Ventajas en Geoquímica
Clusterización
Divide datos en grupos homogéneos
K-Means para núcleos Cu-Mo; DBSCAN para outliers As en rocas superficiales ​
Reducción Dimensional
Proyecta alta dim (ej. 107 vars ICP) a 2-3D
PCA preserva varianza leyes; t-SNE visualización no lineal ​
Asociación
Reglas tipo "Si litología X, entonces alto Mo"
Apoyo a interpretación mineralógica ​
Casos Reales en Minería
Exploración: Clustering identifica dominios geoquímicos en muestras superficiales para priorizar perforaciones.
Geotecnia: DBSCAN detecta anomalías de riesgo en estabilidad de taludes y macizos.
Procesos: K-Means optimiza flotación agrupando condiciones operativas por recuperación mineral.
Ambiental: Análisis no supervisado predice drenaje ácido desde composición de rocas.
​

Lección 2: Técnicas de Clusterización
Escenarios de Aplicación
La clusterización se aplica en exploración minera para segmentar muestras geoquímicas sin etiquetas, definiendo dominios de mineralización (ej. zonas Cu altas vs fondos bajos), optimizando flotación por tipos de mineral, definiendo dominios getecnicos/geometalurgicos o detectando anomalías geotécnicas en macizos.
Ventajas y Desventajas
Ventajas: Descubre grupos naturales sin labels; maneja alta dimensionalidad geoquímica. Da recomendaciones prácticas y directas que guían decisiones operativas en exploración minera, basadas en los clústeres encontrados.
Ejemplos Concretos
Targeting: "Clúster 3 (alto Cu-Mo) en sector NE → priorizar 5 perforaciones infill ahí".
Perforación: "Clúster 1 (anomalía As) indica halo periférico → extender grid 200m para capturar extensiones".

Desventajas: Sensible a escalado/outliers; requiere validación (silueta); interpretabilidad depende de features.
Comparación Algoritmos
Algoritmo
Principio Teórico
Ventajas
Desventajas
K-Means
Particiona en K esféricos por centroides
Rápido/escalable; simple para grandes datasets ​
Requiere K previo; sensible outliers/no esféricos ​
DBSCAN
Densidad: núcleos/ε/MinPts
Detecta ruido/arbitrarios shapes; sin K fijo ​
Sensible parámetros; lento en altas dimensiones ​
Jerárquico
Dendrograma bottom-up/top-down
No asume K; visualiza jerarquía
Computacionalmente costoso O(n²); no escalable.​
Asociación a Problemas Reales
K-Means: Datos esféricos/voluminosos, ej. dominios geoquimicos en miles de muestras superficiales.​
DBSCAN: Formas irregulares/ruido, ej. anomalías As en geoquímica con outliers barrenos.​
Jerárquico: Jerarquías geológicas, ej. subdominios litológicos/volcanoclásticos en exploración.​

LECCIÓN 3: Preparación Dataset Alta Dimensión
Cada fila del dataset representa una muestra de roca superficial con sus analisis geoquimicos de roca total, en algunos casos se especifica litologia, alteracion y metodo. Es una fuente de datos real de exploración por lo que las coordenadas y la empresa se mantendran en secreto por confidencialidad para evitar que competencia ocupe esta data.
3.1 Preparación de dataset inicial
Dataset inicial:
• Muestras: 2,671 
• Variables originales: 103 columnas
• Missing (-99999): 60-90% en elementos traza
• Cu máximo detectado: 20,000 ppm (ICP-EF)
3.1.1 Estrategia Preprocesamiento:
1. Reemplazo sistemático: -99999 → NaN → Imputación mediana
2. Control outliers: Clip percentiles 1-99 (preserva top 38 anomalías Cu>1,000ppm)  
3. Selección 20 variables geoquímicas clave (alta dimensionalidad óptima):
   - Target: Cu_ppm_ICP, Mo_ppm_ICP
   - Pathfinders: As, Au, Ag, Pb, Zn, Sb  
   - Base metals: Cu variantes (AA)
   - Mayores: Fe_pct, S_pct, Al_pct, Ca_pct
→ X.shape final: (2671, 20)
3.1.2 Validación Post-procesamiento:

Cu ppm ICP:
• Máx: 20,000 ppm ✓ (10 targets prioritarios)
• Mediana: 43 ppm (fondo regional)
• Anomalías >1,000 ppm: 38 (2.8% población)

Correlaciones Spearman:
• Cu-Mo: +0.122 (pathfinder válido)
• Cu-S: +0.290 (sulfuros asociados)
3.1.3 Justificación Selección Variables: 
• 20 vars → ~90% varianza esperada PCA (5 componentes)
• Evita curse of dimensionality (80+ vars ruidosas)
• Foco sistema porphyry Cu-Mo-As
• Dataset exportado: 'geoquimica_limpia_leccion3.csv'
3.1.4 Resultados EDA del dataset inicial
A partir del dataset preprocesado se realizó un EDA geoquímico básico (histogramas logarítmicos, matriz de correlación y scatter Cu–Mo–As):
Al analizar los histogramas logarítmicos, se observa una altísima frecuencia central (barra dominante) que corresponde a la imputación de la mediana en muestras con valores bajo el límite de detección original (-99999).

El análisis de correlación Spearman indica asociaciones moderadas entre Cu y S, Zn y Fe (0.18–0.32), mientras que Cu–Mo presenta una correlación positiva pero débil (0.122), coherente con un sistema tipo pórfido donde Mo actúa como pathfinder secundario, aunque comunemente con una correlacion más marcada en Cu y Mo.

3.2 Implementar PCA y t-SNE con scikit-learn
Se aplicaron técnicas de reducción de dimensionalidad al dataset df_key (2671 muestras × 10 variables geoquímicas clave) utilizando la biblioteca scikit-learn.
3.2.1 Preprocesamiento: Escalado Robusto
Previo a la reducción dimensional, se aplicó RobustScaler(). Al analizar los histogramas logarítmicos (Ver Fig. X), se observa una altísima frecuencia central (barra dominante) que corresponde a la imputación de la mediana en muestras con valores bajo el límite de detección original (-99999). Hacia la derecha, se extienden colas con valores de alta ley (mineralización anómala genuina, como los 20,000 ppm de Cu, correspondientes a log~10). Estos valores altos no deben ser eliminados, ya que representan el objetivo de exploración. El uso de RobustScaler es ideal en este escenario, ya que estandariza las escalas basándose en la mediana y el rango intercuartílico, impidiendo que el enorme volumen de valores imputados o las anomalías geológicas extremas distorsionen el modelo matemático. El resultado fue una matriz X_scaled de (2671, 10).
3.2.2 Análisis de Componentes Principales (PCA)
Se configuró el modelo PCA para retener el 95% de la varianza explicada (n_components=0.95).
Los resultados técnicos obtenidos fueron:
Número de componentes (PCs): 2.
Varianza explicada: PC1 capturó un 93.0% y PC2 un 5.7%, sumando un 98.7% de la varianza total con solo dos dimensiones.
Análisis de Loadings (PC1): El análisis de los pesos de las variables originales sobre el Componente Principal 1 revela que el cobre (Cu_ppm_ICP) es el driver casi absoluto, con un loading de 0.994. Esto indica que el PC1 representa el gradiente geoquímico directo entre el "Fondo Regional vs. Mineralización de Cobre".

3.2.3 t-Distributed Stochastic Neighbor Embedding (t-SNE)
Se aplicó t-SNE sobre los componentes reducidos de PCA para explorar estructuras no lineales, configurando una perplejidad adaptativa (perplexity=min(30, len(X)//10)) para preservar la topología local de la mineralización frente al fondo, resultando en un espacio 2D de (2671, 2).

3.3 Visualizar y comparar los resultados
Para evaluar el comportamiento de los algoritmos de reducción dimensional y su capacidad para aislar las anomalías geoquímicas, se generaron visualizaciones comparativas en espacios 2D 
Análisis de PCA (Lineal):
PCA PC1 vs PC2 (Arriba Izquierda): Al proyectar los datos sobre los dos componentes principales que capturan el 98.7% de la varianza (93% el PC1 y 6% el PC2), se observa una distribución en forma de "L". El eje horizontal (PC1) representa el gradiente principal de mineralización. La escala de colores muestra que las muestras de fondo geológico (tonos púrpuras oscuros) se aglomeran cerca del origen, mientras que las muestras anómalas de alta ley (>10,000 ppm Cu, en tonos amarillos) se distancian drásticamente hacia los valores positivos del PC1.
PCA Coloreado por Litología Principal (Abajo Izquierda): Al aislar las seis litologías más frecuentes en el espacio del PCA, se observa que la dispersión a lo largo del gradiente de mineralización (eje PC1) está dominada por litologías específicas. Particularmente, la "andesita" (puntos rosados) presenta una extensión significativa hacia valores positivos del PC1 y valores negativos del PC2, lo que sugiere que esta roca huésped tiene una alta favorabilidad o permeabilidad para albergar la mineralización de cobre en este proyecto. Las litologías como "toba riolítica" se mantienen aglomeradas en el origen (zona estéril).
Análisis de t-SNE (No Lineal):
Espacio Topológico t-SNE 2D (Arriba Derecha): A diferencia de la dispersión continua y ortogonal del PCA, t-SNE proyecta los datos basándose en similitudes probabilísticas locales, formando geometrías complejas, "islas" y penínsulas. La mineralización anómala de cobre (puntos amarillos y naranjas) se ubica en el extremo de una de estas "penínsulas", indicando una transición gradual pero geológicamente distintiva desde el fondo regional hacia la alta ley.
Identificación de Targets de Cobre (Abajo Derecha): Al aplicar un umbral de corte estricto (Cu > 1,000 ppm) para aislar las 38 muestras consideradas "Targets Minerales", la proyección t-SNE demuestra su gran valor visual. Los targets (puntos rojos) se agrupan de manera extremadamente compacta y se segregan topológicamente en el límite derecho del gráfico, muy alejados de la extensa nube del fondo geológico (puntos celestes).
Comparativa Técnica:
Mientras que PCA permite cuantificar linealmente el vector de mineralización (identificando que el 93% del sistema se explica por el Cu) y correlacionarlo con la litología huésped (andesitas), t-SNE demuestra ser una herramienta superior para aislar espacialmente las anomalías en un clúster visualmente inconfundible, facilitando la delimitación de zonas objetivo.

3.4 Justificar cuál técnica conviene para el problema actual
Para este problema específico de identificación y segmentación de anomalías geoquímicas (targets minerales), la técnica más conveniente es una estrategia combinada, utilizando PCA como el motor analítico principal para la modelación, y t-SNE exclusivamente como herramienta de apoyo visual.
A continuación, se justifican las razones técnicas y geológicas de esta elección:
1. Interpretabilidad de las variables (Ventaja decisiva de PCA)
En la exploración mineral, es fundamental entender qué variables controlan la segmentación. PCA proporciona loadings (pesos) matemáticos exactos. Al analizar el PC1, pudimos cuantificar que el 93% de la varianza del sistema está controlada directamente por la ley de Cobre (Cu_ppm_ICP = 0.994). t-SNE, por el contrario, genera ejes topológicos abstractos que no tienen una interpretación física ni geoquímica directa, comportándose como una "caja negra".
2. Preservación de la varianza global y distancias reales
PCA es una transformación lineal que preserva las distancias relativas globales entre las muestras. Esto significa que la gran diferencia matemática entre el fondo regional (43 ppm) y la anomalía extrema (20,000 ppm) se mantiene intacta en el espacio vectorial. t-SNE distorsiona las distancias globales para forzar la agrupación local, lo cual puede generar percepciones erróneas sobre la magnitud real de una anomalía geoquímica al momento de aplicar algoritmos de clusterización basados en distancia (como K-Means).
3. Determinismo y Escalabilidad Comercial
El objetivo final del proyecto es crear un modelo escalable. PCA calcula una matriz de transformación fija; si el día de mañana se obtienen 500 nuevas muestras, estas pueden proyectarse instantáneamente en el mismo espacio PCA precalculado para predecir si caen en la zona anómala. t-SNE es un algoritmo estocástico y no paramétrico; no permite incorporar nuevos datos fácilmente sin tener que recalcular todo el mapa desde cero, lo que lo hace ineficiente para un pipeline de producción continuo.
El rol complementario de t-SNE:
A pesar de sus limitaciones para el modelado duro, t-SNE es la técnica superior para la presentación de resultados. Su capacidad para resolver relaciones no lineales permite segregar visualmente de manera mucho más nítida las 38 muestras objetivo (targets) en un clúster fuertemente aislado.
Conclusión:
Para el problema actual, PCA es la técnica elegida para reducir el ruido y alimentar los algoritmos de clusterización (K-Means, DBSCAN y Jerárquico) en la siguiente etapa, garantizando robustez matemática, reproducibilidad y significado geológico. Las predicciones resultantes se proyectarán luego sobre el mapa t-SNE para su visualización y presentación ejecutiva a los tomadores de decisiones.

4. Aplicación práctica de Clusterización con Python
4.1 Implementación del Pipeline de Clusterización
Se desarrolló un pipeline de Machine Learning no supervisado para segmentar las muestras geoquímicas utilizando la matriz reducida proveniente del Análisis de Componentes Principales (X_pca de dimensión 2671 × 2). Se seleccionó esta matriz porque condensa el 98.7% de la varianza del sistema y elimina el ruido de la alta dimensionalidad.
Se aplicaron tres algoritmos con paradigmas distintos:
1. K-Means: Particional, basado en centroides (distancia euclidiana).
2. Agrupamiento Jerárquico (Agglomerative): Basado en conectividad, utilizando el método Ward para minimizar la varianza intra-clúster.
3. DBSCAN: Basado en densidad espacial.
4.2 Determinación del Número Óptimo de Clústeres (K)
Para los algoritmos paramétricos (K-Means y Jerárquico), fue necesario calcular a priori el número óptimo de agrupaciones. Se ejecutaron iteraciones de K=2 hasta K=9, evaluando el rendimiento matemático de cada partición mediante dos métricas complementarias.
​
1. Método del Codo (Elbow Method): La curva de Inercia (suma de distancias al cuadrado intra-clúster) muestra una inflexión pronunciada (el "codo") entre K=2 y K=4. A partir de K=4, la inercia decrece de forma casi lineal, sugiriendo que añadir más clústeres no aporta una partición natural significativa.
2. Coeficiente de Silueta: Esta métrica, que evalúa la cohesión interna frente a la separación externa (donde valores más cercanos a 1 son mejores), alcanzó su máximo absoluto en K=2 (Score = 0.990). Se observa un segundo pico local menor en K=4 (Score = 0.986), tras lo cual el rendimiento cae drásticamente.
Justificación de K=2:
Matemáticamente, la Silueta sugiere categóricamente K=2. Desde el dominio geológico, este resultado es altamente coherente. La estructura principal de varianza capturada por el PCA está dominada por una elongación extrema unidireccional (las altas leyes de cobre). Por lo tanto, el algoritmo está particionando la base de datos de la forma más natural posible: Clúster 0 (Fondo Geológico regional) y Clúster 1 (Anomalías o Población Mineralizada).
Esta partición dual es respaldada visualmente por el Dendrograma del Agrupamiento Jerárquico.

 El enlace Ward revela que la mayor distancia de disimilitud (eje Y) ocurre justamente en la primera ramificación, dividiendo el set de datos en dos macrogrupos principales (naranja y verde) a una distancia superior a los 80,000 puntos de enlace, confirmando que K=2 es la estructura jerárquica dominante del sistema geoquímico.​
4.3 Ejecución de los Algoritmos sobre el Dataset
Con el parámetro óptimo definido (k=2), se procedió a instanciar y entrenar los modelos sobre X_pca:
K-Means: Se configuró con n_clusters=2 y n_init=10 iteraciones aleatorias.
Jerárquico Agglomerative: Se configuró con n_clusters=2 utilizando el criterio Ward.
DBSCAN: Al ser un algoritmo basado en densidad que no requiere establecer K, se ajustaron sus parámetros a eps=0.5 y min_samples=10. Los resultados indicaron la detección de 1 macrorregión densa principal y muestras clasificadas como 'ruido' (-1). Geológicamente, este comportamiento es esperado y muy útil: DBSCAN clasificó la inmensa mayoría de las muestras estériles como un único bloque (el fondo de baja ley), aislando las muestras de alta ley del extremo del PCA como si fueran outliers o "ruido" espacial.

5. Evaluación Resultados
5.1 Comparación y Consistencia de las Segmentaciones
Al evaluar visualmente el comportamiento de los modelos sobre el espacio de reducción dimensional, se constata que K-Means y el Agrupamiento Jerárquico presentan una utilidad operativa muy superior a DBSCAN para este problema geoquímico específico. Ver Figura: 

​Superioridad del Enfoque Paramétrico (K-Means y Jerárquico):

Conclusión técnica: K-Means y Jerárquico demuestran ser los modelos más aptos y robustos para segmentar categóricamente "Roca Estéril" versus "Target Mineral", mientras que DBSCAN resulta deficiente para delinear límites económicos claros sin una sintonía fina adicional.
1. Superioridad del Enfoque Paramétrico (K-Means y Jerárquico):
Forzados a K=2, estos algoritmos lograron una segmentación geológicamente coherente y accionable. Realizaron un corte estricto en el extremo de alta varianza del PC1 (zona de alta ley de cobre). El Clúster 0 agrupa con éxito el fondo geológico (estéril), mientras que el Clúster 1 actúa como un filtro muy selectivo, aislando exclusivamente el núcleo de la anomalía (mineralización de alta ley). Operativamente, esto define un Target claro y directo para exploración.
2. Limitaciones Operativas de DBSCAN:
El algoritmo basado en densidad (eps=0.5, min_samples=10) agrupó la porción más compacta del set de datos como un único clúster (el fondo estéril), y catalogó toda la cola de dispersión del PC1 como "Ruido Espacial" (-1). Si bien en detección de anomalías el "ruido" estadístico corresponde a la mineralización que escapa de la norma, el algoritmo carece de resolución práctica: introduce en la misma categoría de "ruido" tanto a muestras con leve alteración (baja ley) como a los targets críticos de 20,000 ppm. Desde el punto de vista de la exploración minera, una clasificación tan amplia no permite priorizar zonas de perforación.

5.2 Recomendaciones y Usos Comerciales 
El sistema de Machine Learning desarrollado (Reducción Dimensional + Segmentación) aporta soluciones directas a la operación del departamento de Inteligencia de Negocios y Exploraciones:
1. Definición Automatizada de Zonas de Perforación (Drilling):
Al mapear las muestras catalogadas como "Ruido/Anomalía" por DBSCAN a sus coordenadas geográficas reales, la empresa puede generar polígonos automáticos de alto potencial. Esto permite focalizar los recursos de perforación (CAPEX) en las áreas donde el algoritmo confirma estadísticamente un halo mineralizado.
2. Detección Temprana (Early Warning System):
El modelo PCA entrenado puede integrarse en el software de la empresa. Al recibir nuevos análisis de laboratorio, el sistema proyecta instantáneamente los nuevos datos sobre el espacio PCA y determina si el nuevo sondaje ha interceptado el Clúster Objetivo, emitiendo alertas automatizadas antes de que se realice un largo modelado manual o bivariado.



