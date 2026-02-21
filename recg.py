# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 19:37:02 2024

@author: raiun
"""
#recognition code
'''
import cv2
import numpy as np
import os
from mtcnn import MTCNN
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from dataset import create_face_dataset  # Import your function

# Load the trained model
model = load_model('face_recognition_model.h5')

# Initialize MTCNN model for face detection
detector = MTCNN()

# Set up the dataset directory
dataset_dir = 'face_dataset'

# Function to recognize faces
def recognize_face(frame):
    faces = detector.detect_faces(frame)
    recognized_faces = []

    for face in faces:
        x, y, width, height = face['box']
        x, y = max(0, x), max(0, y)  # Ensure coordinates are non-negative
        face_img = frame[y:y+height, x:x+width]
        face_img = cv2.resize(face_img, (224, 224))  # Resize to model input size
        face_img = img_to_array(face_img) / 255.0  # Normalize the image
        face_img = np.expand_dims(face_img, axis=0)  # Expand dimensions to match model input

        # Predict the class of the face
        predictions = model.predict(face_img)
        max_index = np.argmax(predictions[0])
        confidence = predictions[0][max_index]

        # Get the class label (directory name) from dataset
        class_labels = os.listdir(dataset_dir)

        if confidence < 0.5:  # Set a confidence threshold
            recognized_faces.append((None, (x, y, width, height)))  # Unknown
        else:
            label = class_labels[max_index]
            print(f"Parsing label: {label}")

            parts = label.split('_')
            if len(parts) != 2:  # Check if there are exactly two parts
                print(f"Unexpected label format: {label}")
                recognized_faces.append((None, (x, y, width, height)))  # Mark as unknown
            else:
                reg_no, name = parts
                recognized_faces.append((f"{name} (Reg No: {reg_no})", (x, y, width, height)))

    return recognized_faces

# Main loop for face recognition
def main():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        recognized_faces = recognize_face(frame)

        for label, (x, y, width, height) in recognized_faces:
            if label is None:
                label = "Unknown"
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.rectangle(frame, (x, y), (x+width, y+height), (0, 0, 255), 2)

                # Ask for registration of unknown person
                cv2.imshow("Face Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord('r'):  # Press 'r' to register unknown
                    reg_no = input("Enter Registration Number: ")
                    name = input("Enter Name: ")
                    create_face_dataset(reg_no, name)  # Reuse your dataset creation function
                    print(f"Registered {name} (Reg No: {reg_no})")
                    continue

            else:
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.rectangle(frame, (x, y), (x+width, y+height), (0, 255, 0), 2)

        cv2.imshow("Face Recognition", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
'''
#______________________________________________________________________________#
'''import cv2
import numpy as np
import os
from mtcnn import MTCNN
from joblib import load
from skimage.feature import hog
from skimage.color import rgb2gray
from dataset import create_face_dataset  # Import your function for new registrations

# Load the trained SVM model
model = load('face_recognition_knn_model_with_modifications.joblib')

# Initialize MTCNN model for face detection
detector = MTCNN()

# Set up the dataset directory
dataset_dir = 'face_dataset'



# Function to extract HOG features
def extract_hog_features(img):
    img = cv2.resize(img, (224, 224))  # Resize for consistency with training
    img_gray = rgb2gray(img)  # Convert to grayscale
    hog_features = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), orientations=9)
    return hog_features

# Function to recognize faces
def recognize_face(frame):
    faces = detector.detect_faces(frame)
    recognized_faces = []

    for face in faces:
        x, y, width, height = face['box']
        x, y = max(0, x), max(0, y)  # Ensure coordinates are non-negative
        face_img = frame[y:y + height, x:x + width]

        # Extract HOG features
        features = extract_hog_features(face_img)
        features = features.reshape(1, -1)  # Reshape for model input

        # Predict the class of the face
        prediction = model.predict(features)

        # Use the predicted label directly
        label = prediction[0]  # Directly use the predicted class label
        confidence = max(model.predict_proba(features)[0])  # KNN probability score


        if confidence < 0.5:  # Adjust confidence threshold as needed
            recognized_faces.append((None, (x, y, width, height)))  # Unknown
        else:
            # Get class labels from directory names
            #print(f"Parsing label: {label}")
            parts = label.split('_')
            if len(parts) != 2:
                print(f"Unexpected label format: {label}")
                recognized_faces.append((None, (x, y, width, height)))  # Mark as unknown
            else:
                reg_no, name = parts
                recognized_faces.append((f"{name} (Reg No: {reg_no})", (x, y, width, height)))

    return recognized_faces


# Main loop for face recognition
def main():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        recognized_faces = recognize_face(frame)

        for label, (x, y, width, height) in recognized_faces:
            if label is None:
                label = "Unknown"
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.rectangle(frame, (x, y), (x+width, y+height), (0, 0, 255), 2)

                # Ask for registration of unknown person
                cv2.imshow("Face Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord('r'):  # Press 'r' to register unknown
                    reg_no = input("Enter Registration Number: ")
                    name = input("Enter Name: ")
                    create_face_dataset(reg_no, name)  # Call dataset creation function
                    print(f"Registered {name} (Reg No: {reg_no})")
                    continue

            else:
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.rectangle(frame, (x, y), (x+width, y+height), (0, 255, 0), 2)

        cv2.imshow("Face Recognition", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
'''
#-----------------------------------------------------------------------------#

import cv2
import numpy as np
import os
from mtcnn import MTCNN
from joblib import load
from skimage.feature import hog
from skimage.color import rgb2gray
from dataset import create_face_dataset  # Import your function for new registrations
from sklearn.preprocessing import LabelEncoder

# Load the trained KNN model and label encoder
model = load('face_recognition_knn_model_with_modifications.joblib')
label_encoder = load('label_encoder.joblib')  # Ensure this label encoder is saved during training

# Initialize MTCNN model for face detection
detector = MTCNN()

# Set up the dataset directory
dataset_dir = 'face_dataset'


# Function to extract HOG features
def extract_hog_features(img):
    img = cv2.resize(img, (224, 224))  # Resize for consistency with training
    img_gray = rgb2gray(img)  # Convert to grayscale
    hog_features = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), orientations=9)
    return hog_features


# Function to recognize faces
# Function to recognize faces
def recognize_face(frame):
    faces = detector.detect_faces(frame)
    recognized_faces = []

    for face in faces:
        x, y, width, height = face['box']
        x, y = max(0, x), max(0, y)  # Ensure coordinates are non-negative
        face_img = frame[y:y + height, x:x + width]

        # Extract HOG features
        features = extract_hog_features(face_img)
        features = features.reshape(1, -1)  # Reshape for model input

        # Predict the class of the face
        prediction = model.predict(features)
        prob = model.predict_proba(features)
        confidence = max(prob[0])  # KNN probability score

        # Debugging: Print the predicted label and confidence
        print(f"Predicted label: {prediction[0]}, Confidence: {confidence}")

        # If the confidence is less than 0.5, classify as unknown
        if confidence < 0.5:
            recognized_faces.append(("Unknown", (x, y, width, height)))  # Unknown
        else:
            # Map numeric label back to the original string label
            numeric_label = prediction[0]
            label = label_encoder.inverse_transform([numeric_label])[0]  # Decode the label

            # Split the label into reg_no and name (assuming the format was 'reg_no_name')
            parts = label.split('_')
            if len(parts) != 2:
                print(f"Unexpected label format: {label}")
                recognized_faces.append(("Unknown", (x, y, width, height)))  # Mark as unknown
            else:
                reg_no, name = parts
                recognized_faces.append((f"{name} (Reg No: {reg_no})", (x, y, width, height)))

    return recognized_faces



# Main loop for face recognition
def main():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        recognized_faces = recognize_face(frame)

        for label, (x, y, width, height) in recognized_faces:
            if label is None:
                label = "Unknown"
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.rectangle(frame, (x, y), (x+width, y+height), (0, 0, 255), 2)

                # Ask for registration of unknown person
                cv2.imshow("Face Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord('r'):  # Press 'r' to register unknown
                    reg_no = input("Enter Registration Number: ")
                    name = input("Enter Name: ")
                    create_face_dataset(reg_no, name)  # Call dataset creation function
                    print(f"Registered {name} (Reg No: {reg_no})")
                    continue

            else:
                # Display the name and reg number on the frame
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.rectangle(frame, (x, y), (x+width, y+height), (0, 255, 0), 2)

        cv2.imshow("Face Recognition", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
