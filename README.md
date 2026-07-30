# Autoencoder para Reducción de Dimensionalidad de Dígitos Manuscritos

Descripción

Este proyecto implementa un Autoencoder utilizando TensorFlow/Keras para aprender representaciones latentes de imágenes de dígitos manuscritos del dataset Digits de Scikit-Learn.

A diferencia de un clasificador tradicional, este modelo no utiliza las etiquetas durante el entrenamiento, por lo que constituye un ejemplo de Aprendizaje Autosupervisado (Self-Supervised Learning). El objetivo del modelo consiste en reconstruir la imagen de entrada después de comprimirla en un espacio latente de únicamente 2 dimensiones.

Una vez entrenado, el encoder permite visualizar cómo la red neuronal organiza automáticamente imágenes similares en grupos (clusters), demostrando que es capaz de aprender características relevantes sin conocer la clase de cada imagen.

Objetivos

Implementar un Autoencoder completamente conectado.
Aplicar reducción de dimensionalidad de 64 variables a únicamente 2 características.
Reconstruir imágenes originales a partir del espacio latente.
Visualizar el comportamiento del entrenamiento mediante la función de pérdida.
Analizar cómo la red organiza patrones similares en un espacio bidimensional.
Dataset

Se utiliza el dataset Digits incluido en Scikit-Learn.

Características:

1,797 imágenes
Resolución de 8 × 8 píxeles
Valores de intensidad entre 0 y 16
10 clases (0–9)

Aunque el dataset contiene etiquetas, estas únicamente se utilizan para colorear la visualización final. Durante el entrenamiento, la red nunca tiene acceso a ellas.

Arquitectura del Modelo

El Autoencoder está compuesto por dos partes:

Encoder
Entrada (64)
      │
Dense(32, ReLU)
      │
Dense(2, Linear)

El encoder comprime cada imagen de 64 características en un vector de únicamente 2 dimensiones.

Decoder
Latente (2)
      │
Dense(32, ReLU)
      │
Dense(64, Sigmoid)

El decoder intenta reconstruir la imagen original utilizando únicamente la información almacenada en el espacio latente.

Flujo del Proyecto
Dataset
   │
Normalización
   │
Entrenamiento del Autoencoder
   │
Reconstrucción de imágenes
   │
Evaluación de Loss
   │
Obtención del Espacio Latente
   │
Visualización de Clusters
Tecnologías Utilizadas
Python 3
NumPy
Matplotlib
Scikit-Learn
TensorFlow / Keras
Instalación

Clonar el repositorio:

git clone https://github.com/tu_usuario/nombre-del-repositorio](https://github.com/ikerorozco/Autoencoder-Reduccion-de-Dimensionalidad.git

Entrar al proyecto:

cd Autoencoder-Reduccion-de-Dimensionalidad

Instalar dependencias:

pip install numpy matplotlib scikit-learn tensorflow
Ejecución

Ejecutar:

python autoencoder.py
Resultados

El programa genera tres visualizaciones principales.

1. Reconstrucción de Imágenes

Se muestran imágenes originales junto con sus reconstrucciones generadas por el decoder.

Esto permite evaluar qué tanta información logró conservar el cuello de botella de dos dimensiones.

2. Curva de Pérdida

Se grafica la pérdida de entrenamiento y validación durante las 60 épocas.

Una disminución simultánea de ambas curvas indica que el modelo está aprendiendo una representación útil sin sobreajustarse significativamente.

3. Espacio Latente

Cada imagen es proyectada a dos dimensiones utilizando únicamente el encoder.

Posteriormente los puntos se colorean utilizando la etiqueta real (solo para visualización).

El resultado muestra cómo la red aprendió a organizar imágenes similares formando grupos, aun cuando nunca recibió información sobre las clases durante el entrenamiento.
