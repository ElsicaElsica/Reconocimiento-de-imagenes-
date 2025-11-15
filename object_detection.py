import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

# Cargar modelo preentrenado MobileNetV2 con pesos de ImageNet
model = MobileNetV2(weights='imagenet')

# Abrir la cámara web
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se pudo abrir la cámara web.")
    exit()

print("Presiona 'q' para salir.")

while True:
    # Capturar frame
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo capturar el frame.")
        break

    # Preprocesar la imagen para el modelo
    img = cv2.resize(frame, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convertir a RGB
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    # Hacer predicción
    preds = model.predict(img, verbose=0)
    decoded_preds = decode_predictions(preds, top=1)[0]
    label = decoded_preds[0][1]
    confidence = decoded_preds[0][2]

    # Mostrar la predicción en el frame
    text = f"{label}: {confidence:.2f}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Mostrar el frame
    cv2.imshow('Reconocimiento de Objetos', frame)

    # Salir si se presiona 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberar recursos
cap.release()
cv2.destroyAllWindows()