import cv2
import os
import numpy as np

def train_model():
    dataset_path = "dataset/"
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = [], []

    for file in os.listdir(dataset_path):
        if file.endswith(".jpg"):
            img = cv2.imread(os.path.join(dataset_path, file), cv2.IMREAD_GRAYSCALE)
            id = int(file.split("_")[1])
            faces.append(img)
            ids.append(id)

    recognizer.train(faces, np.array(ids))
    recognizer.write("trained_model/face_model.yml")
    print("✅ Model trained and saved!")

train_model()
