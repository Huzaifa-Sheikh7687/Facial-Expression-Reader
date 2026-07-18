import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load Model
model = load_model('fer2013_mini_XCEPTION.102-0.66.hdf5', compile=False)

# Emotion Labels
emotion_labels = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Sad',
    'Surprise',
    'Neutral'
]

# Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

# Webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:

        roi_gray = gray[y:y+h, x:x+w]

        # Improve image quality
        roi_gray = cv2.equalizeHist(roi_gray)
        roi_gray = cv2.GaussianBlur(
            roi_gray,
            (3, 3),
            0
        )

        roi_gray = cv2.resize(
            roi_gray,
            (64, 64)
        )

        roi = roi_gray.astype("float32") / 255.0

        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(
            roi,
            verbose=0
        )[0]

        confidence = np.max(prediction)

        if confidence < 0.45:
            label = "Unknown"
        else:
            label = emotion_labels[
                np.argmax(prediction)
            ]

        # Rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 255),
            2
        )

        # Main Label
        text = f"{label} ({confidence*100:.1f}%)"

        cv2.putText(
            frame,
            text,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Show top 3 emotions
        sorted_idx = np.argsort(prediction)[::-1]

        for i in range(3):

            emotion = emotion_labels[
                sorted_idx[i]
            ]

            score = prediction[
                sorted_idx[i]
            ] * 100

            cv2.putText(
                frame,
                f"{emotion}: {score:.1f}%",
                (10, 30 + i*30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

    cv2.imshow(
        "Facial Expression Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()