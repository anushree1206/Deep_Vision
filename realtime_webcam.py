import cv2
import numpy as np
from mtcnn import MTCNN
import tensorflow as tf

IMG_SIZE = 128
model = tf.keras.models.load_model("model/cnn_age_gender_utkface.h5")
detector = MTCNN()

def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img/255.0

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = detector.detect_faces(img_rgb)

    for face in faces:
        x, y, w, h = face["box"]
        x, y = abs(x), abs(y)

        face_crop = img_rgb[y:y+h, x:x+w]
        face_resized = preprocess(face_crop)
        face_resized = np.expand_dims(face_resized, axis=0)

        gender_pred, age_pred = model.predict(face_resized)
        gender = "Male" if gender_pred[0][0] < 0.5 else "Female"
        age = int(age_pred[0][0])

        cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
        cv2.putText(frame, f"{gender}, {age}", (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Webcam Age & Gender Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()