import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# ==============================================================================
# 1. CARGAR Y PREPARAR DATASET
# - El dataset contiene imágenes de dígitos manuscritos en baja resolución (8x8 píxeles).
# - Cada píxel tiene un valor de 0 a 16. Dividir entre 16 es una NORMALIZACIÓN (escalar de 0 a 1),
#   lo cual facilita y acelera la convergencia matemática de las redes neuronales.
# - Es APRENDIZAJE AUTOSUPERVISADO: Guardamos 'y' (etiquetas reales) SOLO para colorear la gráfica 
#   final y comprobar los resultados. La red jamás usará las etiquetas para entrenar.
# ==============================================================================

digits = load_digits()
X = digits.data
y = digits.target  

X = X / 16.0

X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42
)

# ==============================================================================
# 2. CREAR AUTOENCODER (ARQUITECTURA DE COMPRESIÓN)
# - Pasamos de 64 dimensiones (píxeles) a un cuello de botella (Bottleneck) de solo 2 neuronas.
# - El "ENCODER" se encarga de la reducción de dimensionalidad (comprime la información).
# - El "DECODER" intenta reconstruir los 64 píxeles originales a partir de esas 2 variables.
# - ACTIVACIÓN LINEAL en la capa latente: Permite valores positivos y negativos, evitando que los 
#   puntos se queden atrapados en el cero (como pasaría con ReLU) y dando una distribución más orgánica.
# - El modelo se compila con 'binary_crossentropy' porque las entradas están normalizadas entre 0 y 1.
# ==============================================================================

input_dim = 64
encoding_dim = 2  

input_layer = Input(shape=(input_dim,))

# --- ENCODER ---
encoded = Dense(32, activation='relu')(input_layer)
encoded = Dense(encoding_dim, activation='linear')(encoded) 

# --- DECODER ---
decoded = Dense(32, activation='relu')(encoded)
decoded = Dense(input_dim, activation='sigmoid')(decoded)

# Definición de sub-modelos en Keras
autoencoder = Model(input_layer, decoded) # Red de extremo a extremo (Entrada -> Salida clonada)
encoder = Model(input_layer, encoded)     # Red truncada (Entrada -> Espacio Latente)

autoencoder.compile(
    optimizer='adam',
    loss='binary_crossentropy'
)

# ==============================================================================
# 3. ENTRENAMIENTO (LA ESENCIA DEL APRENDIZAJE AUTOSUPERVISADO)
# - Notar que los argumentos son (X_train, X_train). No hay etiquetas de por medio.
# - La red se supervisa a sí misma (Pretext Task / Tarea Auxiliar): su objetivo es adivinar 
#   su propia entrada. El "target" o la respuesta correcta es la misma imagen original.
# ==============================================================================

print("Entrenando el Autoencoder...")
history = autoencoder.fit(
    X_train,
    X_train,
    epochs=60,       
    batch_size=32,
    validation_data=(X_test, X_test),
    verbose=1
)

# ==============================================================================
# 4. RECONSTRUCCIÓN DE IMÁGENES (EVALUACIÓN VISUAL)
# - Aquí se demuestra si el cuello de botella perdió demasiada información o si guardó la esencial.
# - Al comparar las 10 imágenes Originales vs Reconstruidas, el público verá que aunque la imagen
#   reconstruida es un poco más borrosa, mantiene perfectamente la identidad y la forma estructural del número.
# ==============================================================================

reconstructed = autoencoder.predict(X_test)

n = 10
plt.figure(figsize=(20, 4))
for i in range(n):
    # Renderizar imagen original en matriz de 8x8
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(X_test[i].reshape(8, 8), cmap='gray')
    plt.title("Original")
    plt.axis('off')

    # Renderizar clon generado por el Decoder
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(reconstructed[i].reshape(8, 8), cmap='gray')
    plt.title("Reconstruida")
    plt.axis('off')
plt.tight_layout()
plt.show()

# ==============================================================================
# 5. GRÁFICA DE PÉRDIDA (MÉTRICA DE APRENDIZAJE)
# - Muestra cómo disminuye el error (Loss) conforme pasan las épocas.
# - Si la curva de entrenamiento y la de validación caen juntas, significa que el modelo 
#   está generalizando de manera correcta y no existe sobreajuste (Overfitting).
# ==============================================================================

plt.figure(figsize=(10, 4))
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title("Pérdida del Modelo (Loss)")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# ==============================================================================
# 6. REPRESENTACIONES APRENDIDAS (EL ESPACIO LATENTE)
# - Usamos SOLO el 'encoder' para proyectar las imágenes de 64 dimensiones en un plano de 2D (X, Y).
# - CONCLUSIÓN DEL EXPERIMENTO: Al colorear los puntos con 'y_test', observamos cómo el modelo ha 
#   formado CLUSTERS (agrupaciones de color). 
# - La red agrupó los números de forma geométrica por similitud visual (ej: el 0 aislado por ser un círculo, 
#   el 1 por ser una línea recta). ¡Logró clasificar patrones conceptuales sin haber visto etiquetas jamás!
# ==============================================================================

encoded_imgs = encoder.predict(X_test)

plt.figure(figsize=(11, 8))

scatter = plt.scatter(
    encoded_imgs[:, 0], # Coordenada X (Característica Latente 1)
    encoded_imgs[:, 1], # Coordenada Y (Característica Latente 2)
    c=y_test, 
    cmap='tab10',  
    alpha=0.8,     
    edgecolors='none'
)

cbar = plt.colorbar(scatter, ticks=range(10))
cbar.set_label('Dígito Real (Etiqueta)', rotation=270, labelpad=15, fontsize=12)

plt.title("Espacio Latente Bidimensional: Representaciones Aprendidas (Activación Lineal)", fontsize=14, pad=15)
plt.xlabel("Característica Latente 1 (Eje X)", fontsize=12)
plt.ylabel("Característica Latente 2 (Eje Y)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)

# Dibujar las líneas del origen (0,0) para mostrar la distribución en los 4 cuadrantes
plt.axhline(0, color='black', linestyle='-', alpha=0.2)
plt.axvline(0, color='black', linestyle='-', alpha=0.2)

plt.show()