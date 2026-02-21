# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 22:32:53 2024

@author: raiun
"""
#dataset creation
import cv2
import os
from mtcnn import MTCNN

# Initialize MTCNN model for face detection
detector = MTCNN()

# Set up dataset directory
dataset_dir = 'face_dataset'
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

def create_face_dataset(reg_no, name):
    # Create directory for each person with format "RegNo_Name"
    person_dir = os.path.join(dataset_dir, f"{reg_no}_{name}")
    os.makedirs(person_dir, exist_ok=True)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    img_count = 0
    max_images = 100  # Number of images to capture per person

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces in the frame
        faces = detector.detect_faces(frame)
        
        for i, face in enumerate(faces):
            x, y, width, height = face['box']
            x, y = max(0, x), max(0, y)  # Ensure coordinates are non-negative
            face_img = frame[y:y+height, x:x+width]

            # Save face image
            img_path = os.path.join(person_dir, f"{name}_{img_count}.jpg")
            cv2.imwrite(img_path, face_img)
            img_count += 1

            # Draw rectangle around the face
            cv2.rectangle(frame, (x, y), (x+width, y+height), (0, 255, 0), 2)

            if img_count >= max_images:
                break

        # Show the frame
        cv2.imshow("Face Dataset Collection", frame)
        
        if img_count >= max_images:
            print(f"Collected {max_images} images for {name} (Reg No: {reg_no})")
            break
        
        # Press 'q' to exit the loop early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    while True:
        reg_no = input("Enter Registration Number: ")
        name = input("Enter Name: ")
        
        create_face_dataset(reg_no, name)
        print(os.listdir(dataset_dir))

        
        cont = input("Add another person? (y/n): ")
        if cont.lower() != 'y':
            break

