'''# -*- coding: utf-8 -*-
"""
Updated training script with adjustments for better learning behavior.
"""

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# Paths and parameters
dataset_dir = 'face_dataset'
batch_size = 8  # Smaller batch size for better gradient updates
img_height, img_width = 224, 224  # Standard size for MobileNetV2
num_epochs = 30  # Increase epochs for more learning time
initial_learning_rate = 1e-4  # Increased learning rate for effective weight updates
lr_schedule = ExponentialDecay(
    initial_learning_rate=initial_learning_rate,
    decay_steps=1000,
    decay_rate=0.9,
    staircase=True
)

# Enhanced Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=30,
    zoom_range=0.3,
    width_shift_range=0.3,
    height_shift_range=0.3,
    brightness_range=(0.7, 1.3),
    horizontal_flip=True,
    validation_split=0.2  # 80-20 train-validation split
)

train_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# Calculate class weights to manage potential imbalance
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights))

# Load MobileNetV2 model pre-trained on ImageNet, exclude top layers
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Freeze all layers except the last 10 for fine-tuning
for layer in base_model.layers[:-10]:
    layer.trainable = False

# Add custom layers for face recognition
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu', kernel_regularizer='l2')(x)  # L2 regularization for regularization
x = Dropout(0.6)(x)  # Higher dropout rate for regularization
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

# Build the complete model
model = Model(inputs=base_model.input, outputs=predictions)

# Compile the model
model.compile(optimizer=Adam(learning_rate=lr_schedule),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Adjusted Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Train the model
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=num_epochs,
    steps_per_epoch=train_generator.samples // batch_size,
    validation_steps=val_generator.samples // batch_size,
    class_weight=class_weights,  # Applying class weights
    callbacks=[early_stopping, reduce_lr]
)

# Save the trained model
model.save('face_recognition_model.h5')
print("Model training complete and saved as face_recognition_model.h5")

# Plotting training and validation accuracy/loss
plt.figure(figsize=(12, 5))

# Plotting Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()

# Plotting Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()

plt.show()
'''

# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 19:20:35 2024

@author: raiun
"""
#training


'''import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers.schedules import ExponentialDecay

# Paths and parameters
dataset_dir = 'face_dataset'
batch_size = 16
img_height, img_width = 224, 224
num_epochs = 20
initial_learning_rate = 0.0001
lr_schedule = ExponentialDecay(
    initial_learning_rate=initial_learning_rate,
    decay_steps=1000,
    decay_rate=0.9,
    staircase=True
)

# Function to check class distribution
def check_class_distribution(directory):
    class_counts = {}
    for class_name in os.listdir(directory):
        class_path = os.path.join(directory, class_name)
        if os.path.isdir(class_path):
            count = len(os.listdir(class_path))
            class_counts[class_name] = count
    return class_counts

# Check class distribution in the dataset directory
class_distribution = check_class_distribution(dataset_dir)
print("Class distribution:", class_distribution)

# Data augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=(0.8, 1.2),
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# Load ResNet50 model
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Freeze all layers except the last 50
for layer in base_model.layers[:-50]:
    layer.trainable = False

# Custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
x = Dropout(0.6)(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

# Build model
model = Model(inputs=base_model.input, outputs=predictions)

# Compile with a learning rate schedule
model.compile(optimizer=Adam(learning_rate=lr_schedule),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)

# Train model
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=num_epochs,
    steps_per_epoch=train_generator.samples // batch_size,
    validation_steps=val_generator.samples // batch_size,
    callbacks=[early_stopping]
)

# Save the trained model
model.save('face_recognition_model.h5')
print("Model training complete and saved as face_recognition_model.h5")

# Plotting
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()

plt.show()'''

'''import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers.schedules import ExponentialDecay

# Paths and parameters
dataset_dir = 'face_dataset'
batch_size = 16
img_height, img_width = 224, 224
num_epochs = 20
initial_learning_rate = 0.0001
lr_schedule = ExponentialDecay(
    initial_learning_rate=initial_learning_rate,
    decay_steps=1000,
    decay_rate=0.9,
    staircase=True
)

# Function to check class distribution in each subset
def check_subset_distribution(generator, subset_name):
    class_counts = {class_name: 0 for class_name in generator.class_indices.keys()}
    for _, labels in generator:
        for i, count in enumerate(labels.sum(axis=0)):
            class_counts[list(generator.class_indices.keys())[i]] += int(count)
        if generator.batch_index == 0:  # Stop once all batches are processed
            break
    print(f"{subset_name} class distribution:", class_counts)
    return class_counts

# Data augmentation with 80-20 train-validation split
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=(0.8, 1.2),
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# Check and verify that each subset has an equal number of images per class
train_class_distribution = check_subset_distribution(train_generator, "Training")
val_class_distribution = check_subset_distribution(val_generator, "Validation")

# Load ResNet50 model
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(img_height, img_width, 3))

# Freeze all layers except the last 50
for layer in base_model.layers[:-50]:
    layer.trainable = False

# Custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
x = Dropout(0.6)(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

# Build model
model = Model(inputs=base_model.input, outputs=predictions)

# Compile with a learning rate schedule
model.compile(optimizer=Adam(learning_rate=lr_schedule),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)

# Train model
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=num_epochs,
    steps_per_epoch=train_generator.samples // batch_size,
    validation_steps=val_generator.samples // batch_size,
    callbacks=[early_stopping]
)

# Save the trained model
model.save('face_recognition_model.h5')
print("Model training complete and saved as face_recognition_model.h5")

# Plotting
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()

plt.show()'''


'''import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from joblib import dump, load


# Paths and parameters
dataset_dir = 'face_dataset'
img_height, img_width = 224, 224

# Feature extraction function
def extract_hog_features(img):
    img = cv2.resize(img, (img_width, img_height))  # Resize to target size
    img_gray = rgb2gray(img)  # Convert to grayscale
    hog_features, _ = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                          orientations=9, visualize=True)
    return hog_features

# Load dataset
def load_data():
    data = []
    labels = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    features = extract_hog_features(img)
                    data.append(features)
                    labels.append(label)
    return np.array(data), np.array(labels)

# Load dataset and split it
X, y = load_data()

# Data Augmentation
# Set up data generator for training data (only to augment training samples)
datagen = ImageDataGenerator(rotation_range=20, width_shift_range=0.2,
                             height_shift_range=0.2, zoom_range=0.2,
                             horizontal_flip=True)

# Split data for cross-validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train an SVM classifier with GridSearch for hyperparameter tuning
param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
grid_search = GridSearchCV(SVC(), param_grid, cv=5)
grid_search.fit(X_train, y_train)

# Best model from grid search
best_clf = grid_search.best_estimator_

# Evaluate the model
y_pred = best_clf.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy:", accuracy)
print("Classification Report:\n", classification_report(y_val, y_pred))

# Save the trained model
model_filename = 'face_recognition_svm_model.joblib'
dump(best_clf, model_filename)
print(f"Model training complete and saved as {model_filename}")

# Plotting confusion matrix
conf_matrix = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(6, 6))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(set(y)))
plt.xticks(tick_marks, set(y), rotation=45)
plt.yticks(tick_marks, set(y))
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.show()

# Perform cross-validation scores for better model assessment
cv_scores = cross_val_score(best_clf, X, y, cv=5)
print(f"Cross-Validation Accuracy: {np.mean(cv_scores)} ± {np.std(cv_scores)}")'''

'''import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from joblib import dump, load

# Paths and parameters
dataset_dir = 'face_dataset'
img_height, img_width = 224, 224

# Feature extraction function with Gaussian noise addition
def extract_hog_features(img):
    img = cv2.resize(img, (img_width, img_height))  # Resize to target size
    img_gray = rgb2gray(img)  # Convert to grayscale
    hog_features, _ = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                          orientations=9, visualize=True)
    noise = np.random.normal(0, 0.1, hog_features.shape)  # Add Gaussian noise
    return hog_features + noise

# Load dataset
def load_data():
    data = []
    labels = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    features = extract_hog_features(img)
                    data.append(features)
                    labels.append(label)
    return np.array(data), np.array(labels)

# Load dataset and split it with larger validation set
X, y = load_data()
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42)

# Data Augmentation with stronger augmentations
datagen = ImageDataGenerator(rotation_range=30, width_shift_range=0.3,
                             height_shift_range=0.3, zoom_range=0.3,
                             horizontal_flip=True)

# Train an SVM classifier with GridSearch for hyperparameter tuning (including 'poly' kernel)
param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf', 'poly'], 'degree': [2, 3, 4]}
grid_search = GridSearchCV(SVC(), param_grid, cv=5)
grid_search.fit(X_train, y_train)

# Best model from grid search
best_clf = grid_search.best_estimator_

# Evaluate the model
y_pred = best_clf.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy (SVM):", accuracy)
print("Classification Report (SVM):\n", classification_report(y_val, y_pred))

# Save the trained model
model_filename = 'face_recognition_svm_model_with_modifications.joblib'
dump(best_clf, model_filename)
print(f"Model training complete and saved as {model_filename}")

# Plotting confusion matrix
conf_matrix = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(6, 6))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(set(y)))
plt.xticks(tick_marks, set(y), rotation=45)
plt.yticks(tick_marks, set(y))
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.show()

# Cross-validation scores for better model assessment
cv_scores = cross_val_score(best_clf, X, y, cv=5)
print(f"Cross-Validation Accuracy (SVM): {np.mean(cv_scores)} ± {np.std(cv_scores)}")

# Train a Logistic Regression model as a simpler alternative
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

# Evaluate Logistic Regression model
y_pred_log = log_reg.predict(X_val)
accuracy_log = accuracy_score(y_val, y_pred_log)
print("Validation Accuracy (Logistic Regression):", accuracy_log)
print("Classification Report (Logistic Regression):\n", classification_report(y_val, y_pred_log))

# Cross-validation for Logistic Regression model
cv_scores_log = cross_val_score(log_reg, X, y, cv=5)
print(f"Cross-Validation Accuracy (Logistic Regression): {np.mean(cv_scores_log)} ± {np.std(cv_scores_log)}")
'''

'''import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from joblib import dump, load

# Paths and parameters
dataset_dir = 'face_dataset'
img_height, img_width = 224, 224

# Feature extraction function with Gaussian noise addition
def extract_hog_features(img):
    img = cv2.resize(img, (img_width, img_height))  # Resize to target size
    img_gray = rgb2gray(img)  # Convert to grayscale
    hog_features, _ = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                          orientations=9, visualize=True)
    noise = np.random.normal(0, 0.1, hog_features.shape)  # Add Gaussian noise
    return hog_features + noise

# Load dataset
def load_data():
    data = []
    labels = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    features = extract_hog_features(img)
                    data.append(features)
                    labels.append(label)
    return np.array(data), np.array(labels)

# Stratified split to maintain class balance in training and validation sets
def stratified_data_split(X, y, test_size=0.3):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    return X_train, X_val, y_train, y_val

# Load dataset and apply stratified split
X, y = load_data()
X_train, X_val, y_train, y_val = stratified_data_split(X, y, test_size=0.3)

# Check the distribution of each class in training and validation sets
unique, counts_train = np.unique(y_train, return_counts=True)
unique_val, counts_val = np.unique(y_val, return_counts=True)
print("Training set class distribution:", dict(zip(unique, counts_train)))
print("Validation set class distribution:", dict(zip(unique_val, counts_val)))

# Data Augmentation with stronger augmentations
datagen = ImageDataGenerator(rotation_range=30, width_shift_range=0.3,
                             height_shift_range=0.3, zoom_range=0.3,
                             horizontal_flip=True)

# Train an SVM classifier with GridSearch for hyperparameter tuning (including 'poly' kernel)
param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf', 'poly'], 'degree': [2, 3, 4]}
grid_search = GridSearchCV(SVC(), param_grid, cv=5)
grid_search.fit(X_train, y_train)

# Best model from grid search
best_clf = grid_search.best_estimator_

# Evaluate the model
y_pred = best_clf.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy (SVM):", accuracy)
print("Classification Report (SVM):\n", classification_report(y_val, y_pred))

# Save the trained model
model_filename = 'face_recognition_svm_model_with_modifications.joblib'
dump(best_clf, model_filename)
print(f"Model training complete and saved as {model_filename}")

# Plotting confusion matrix
conf_matrix = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(6, 6))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(set(y)))
plt.xticks(tick_marks, set(y), rotation=45)
plt.yticks(tick_marks, set(y))
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.show()

# Perform cross-validation using stratified k-fold to ensure balanced evaluation
skf = StratifiedKFold(n_splits=5)
cv_scores = cross_val_score(best_clf, X, y, cv=skf)
print(f"Stratified Cross-Validation Accuracy (SVM): {np.mean(cv_scores)} ± {np.std(cv_scores)}")

# Train a Logistic Regression model as a simpler alternative
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

# Evaluate Logistic Regression model
y_pred_log = log_reg.predict(X_val)
accuracy_log = accuracy_score(y_val, y_pred_log)
print("Validation Accuracy (Logistic Regression):", accuracy_log)
print("Classification Report (Logistic Regression):\n", classification_report(y_val, y_pred_log))

# Cross-validation for Logistic Regression model
cv_scores_log = cross_val_score(log_reg, X, y, cv=skf)
print(f"Stratified Cross-Validation Accuracy (Logistic Regression): {np.mean(cv_scores_log)} ± {np.std(cv_scores_log)}")
'''
###########################################KNNNNNN#############################

'''import os
import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
import matplotlib.pyplot as plt
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from joblib import dump, load

# Paths and parameters
dataset_dir = 'face_dataset'
img_height, img_width = 224, 224

# Feature extraction function with Gaussian noise addition
def extract_hog_features(img):
    img = cv2.resize(img, (img_width, img_height))  # Resize to target size
    img_gray = rgb2gray(img)  # Convert to grayscale
    hog_features, _ = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                          orientations=9, visualize=True)
    noise = np.random.normal(0, 0.1, hog_features.shape)  # Add Gaussian noise
    return hog_features + noise

# Load dataset
def load_data():
    data = []
    labels = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    features = extract_hog_features(img)
                    data.append(features)
                    labels.append(label)
    return np.array(data), np.array(labels)

# Stratified split to maintain class balance in training and validation sets
def stratified_data_split(X, y, test_size=0.3):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    return X_train, X_val, y_train, y_val

# Load dataset and apply stratified split
X, y = load_data()
X_train, X_val, y_train, y_val = stratified_data_split(X, y, test_size=0.3)

# Check the distribution of each class in training and validation sets
unique, counts_train = np.unique(y_train, return_counts=True)
unique_val, counts_val = np.unique(y_val, return_counts=True)
print("Training set class distribution:", dict(zip(unique, counts_train)))
print("Validation set class distribution:", dict(zip(unique_val, counts_val)))

# Data Augmentation with stronger augmentations
datagen = ImageDataGenerator(rotation_range=30, width_shift_range=0.3,
                             height_shift_range=0.3, zoom_range=0.3,
                             horizontal_flip=True)

# Train a k-NN classifier with GridSearch for hyperparameter tuning
param_grid = {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)

# Best model from grid search
best_clf = grid_search.best_estimator_

# Evaluate the k-NN model
y_pred = best_clf.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy (k-NN):", accuracy)
print("Classification Report (k-NN):\n", classification_report(y_val, y_pred))

# Save the trained model
model_filename = 'face_recognition_knn_model_with_modifications.joblib'
dump(best_clf, model_filename)
print(f"Model training complete and saved as {model_filename}")

# Plotting confusion matrix
conf_matrix = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(6, 6))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(set(y)))
plt.xticks(tick_marks, set(y), rotation=45)
plt.yticks(tick_marks, set(y))
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.show()

# Perform cross-validation using stratified k-fold to ensure balanced evaluation
skf = StratifiedKFold(n_splits=5)
cv_scores = cross_val_score(best_clf, X, y, cv=skf)
print(f"Stratified Cross-Validation Accuracy (k-NN): {np.mean(cv_scores)} ± {np.std(cv_scores)}")

# Train a Logistic Regression model as a simpler alternative
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

# Evaluate Logistic Regression model
y_pred_log = log_reg.predict(X_val)
accuracy_log = accuracy_score(y_val, y_pred_log)
print("Validation Accuracy (Logistic Regression):", accuracy_log)
print("Classification Report (Logistic Regression):\n", classification_report(y_val, y_pred_log))

# Cross-validation for Logistic Regression model
cv_scores_log = cross_val_score(log_reg, X, y, cv=skf)
print(f"Stratified Cross-Validation Accuracy (Logistic Regression): {np.mean(cv_scores_log)} ± {np.std(cv_scores_log)}")
'''


########################PARALLEL TIME CALCULATION####################################

'''import os
import cv2
import numpy as np
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from joblib import dump, load
from multiprocessing import Pool

# Paths and parameters
dataset_dir = 'face_dataset'
img_height, img_width = 224, 224

def extract_hog_features(img_path):
    """
    Extracts Histogram of Oriented Gradients (HOG) features from an image and adds Gaussian noise.
    
    Parameters:
    img_path (str): Path to the image file.
    
    Returns:
    np.ndarray: HOG features with Gaussian noise added.
    """
    img = cv2.imread(img_path)
    if img is not None:
        img = cv2.resize(img, (img_width, img_height))  # Resize to target size
        img_gray = rgb2gray(img)  # Convert to grayscale
        hog_features, _ = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                              orientations=9, visualize=True)
        noise = np.random.normal(0, 0.1, hog_features.shape)  # Add Gaussian noise
        return hog_features + noise
    return None

def load_data_parallel():
    """
    Loads the dataset and extracts HOG features in parallel for faster processing.
    
    This function uses multiprocessing to parallelize the feature extraction process
    across multiple CPU cores.
    
    Returns:
    np.ndarray: Feature vectors extracted from the images.
    np.ndarray: Corresponding labels for the images.
    """
    data = []
    labels = []
    # Gather all image paths and their associated labels
    label_dirs = [(os.path.join(dataset_dir, label), label) for label in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, label))]
    img_paths = [(os.path.join(label_path, img_name), label) for label_path, label in label_dirs for img_name in os.listdir(label_path)]
    
    with Pool() as pool:
        # Extract features for all images in parallel
        features = pool.map(extract_hog_features, [img_path for img_path, _ in img_paths])
    
    # Collect features and labels into separate arrays
    for feature, (_, label) in zip(features, img_paths):
        if feature is not None:
            data.append(feature)
            labels.append(label)
    return np.array(data), np.array(labels)

def load_data_serial():
    """
    Loads the dataset and extracts HOG features sequentially (without parallelization).
    
    Returns:
    np.ndarray: Feature vectors extracted from the images.
    np.ndarray: Corresponding labels for the images.
    """
    data = []
    labels = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                feature = extract_hog_features(img_path)
                if feature is not None:
                    data.append(feature)
                    labels.append(label)
    return np.array(data), np.array(labels)

# Measure serial and parallel times for data loading
start_time_serial = time.time()
X_serial, y_serial = load_data_serial()
end_time_serial = time.time()
serial_time = end_time_serial - start_time_serial
print(f"Serial loading time: {serial_time:.2f} seconds")

start_time_parallel = time.time()
X_parallel, y_parallel = load_data_parallel()
end_time_parallel = time.time()
parallel_time = end_time_parallel - start_time_parallel
print(f"Parallel loading time: {parallel_time:.2f} seconds")

# Stratified split to maintain class balance in training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X_parallel, y_parallel, test_size=0.3, random_state=42, stratify=y_parallel)

# Data Augmentation for model generalization
datagen = ImageDataGenerator(rotation_range=30, width_shift_range=0.3,
                             height_shift_range=0.3, zoom_range=0.3,
                             horizontal_flip=True)

# GridSearchCV with parallel processing for hyperparameter tuning
param_grid = {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_train, y_train)

# Cross-validation with StratifiedKFold and parallel processing
skf = StratifiedKFold(n_splits=5)
cv_scores = cross_val_score(grid_search.best_estimator_, X_parallel, y_parallel, cv=skf, n_jobs=-1)

# Print results
print(f"Stratified Cross-Validation Accuracy (k-NN): {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
print(f"Parallel time reduction: {serial_time / parallel_time:.2f}x faster")
'''
#__________________________________________________________________________#

import os
import cv2
import numpy as np
import time
import cProfile
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from joblib import dump, load
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

# Paths and parameters
dataset_dir = 'face_dataset'
img_height, img_width = 224, 224
model_filename = 'face_recognition_knn_model_with_modifications.joblib'

# Check if the model file exists; if so, delete it
if os.path.exists(model_filename):
    os.remove(model_filename)
    print(f"Existing model file '{model_filename}' found and deleted.")

def extract_hog_features(img_path):
    """
    Extracts Histogram of Oriented Gradients (HOG) features from an image and adds Gaussian noise.
    
    Parameters:
    img_path (str): Path to the image file.
    
    Returns:
    np.ndarray: HOG features with Gaussian noise added.
    """
    img = cv2.imread(img_path)
    if img is not None:
        img = cv2.resize(img, (img_width, img_height))
        img_gray = rgb2gray(img)
        hog_features, _ = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                              orientations=9, visualize=True)
        noise = np.random.normal(0, 0.1, hog_features.shape)
        return hog_features + noise
    return None

def load_image_paths():
    """
    Loads image paths and their corresponding labels from the dataset directory.
    
    Returns:
    list: List of tuples containing image paths and their labels.
    """
    img_paths = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_paths.append((os.path.join(label_path, img_name), label))
    return img_paths

def load_data_parallel():
    """
    Loads the dataset and extracts HOG features in parallel for faster processing.
    
    Returns:
    np.ndarray: Feature vectors extracted from the images.
    np.ndarray: Corresponding labels for the images.
    """
    img_paths = load_image_paths()
    data = []
    labels = []
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        features = list(executor.map(extract_hog_features, [img_path for img_path, _ in img_paths]))
    
    for feature, (_, label) in zip(features, img_paths):
        if feature is not None:
            data.append(feature)
            labels.append(label)
    
    return np.array(data), np.array(labels)

def load_data_serial():
    """
    Loads the dataset and extracts HOG features sequentially (without parallelization).
    
    Returns:
    np.ndarray: Feature vectors extracted from the images.
    np.ndarray: Corresponding labels for the images.
    """
    data = []
    labels = []
    img_paths = load_image_paths()
    for img_path, label in img_paths:
        feature = extract_hog_features(img_path)
        if feature is not None:
            data.append(feature)
            labels.append(label)
    return np.array(data), np.array(labels)

# Measure serial and parallel times for data loading
start_time_serial = time.time()
X_serial, y_serial = load_data_serial()
end_time_serial = time.time()
serial_time = end_time_serial - start_time_serial
print(f"Parallel loading time: {serial_time:.2f} seconds")

start_time_parallel = time.time()
X_parallel, y_parallel = load_data_parallel()
end_time_parallel = time.time()
parallel_time = end_time_parallel - start_time_parallel
print(f"Serial loading time: {parallel_time:.2f} seconds")
print(f"Parallel time reduction: { parallel_time/serial_time :.2f}x faster")

# Stratified split to maintain class balance in training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X_parallel, y_parallel, test_size=0.3, random_state=42, stratify=y_parallel)

# Data Augmentation for model generalization
datagen = datagen = ImageDataGenerator(
    rotation_range=40,          # Randomly rotate images by up to 40 degrees
    width_shift_range=0.3,      # Shift images horizontally by up to 30%
    height_shift_range=0.3,     # Shift images vertically by up to 30%
    shear_range=0.2,            # Apply shear transformations with an intensity of 0.2
    zoom_range=0.4,             # Zoom into images by up to 40%
    channel_shift_range=10.0,   # Shift RGB channels by up to 10
    horizontal_flip=True,       # Flip images horizontally
    vertical_flip=True,         # Flip images vertically, useful if the dataset allows it
    brightness_range=[0.7, 1.3],# Adjust brightness randomly within the range
    fill_mode='nearest'         # Fill mode to handle empty pixels after transformations
)

param_grid = {
    'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15],  # Broader range for neighbors
    'weights': ['uniform', 'distance'],
    'p': [1, 2]  # Adding distance metrics: Manhattan (p=1) and Euclidean (p=2)
}

grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_train, y_train)

# Saving the best model after training
best_clf = grid_search.best_estimator_
dump(best_clf, model_filename)
print(f"Model saved as {model_filename}")

# Optional: Load model if saved previously
try:
    loaded_model = load(model_filename)
    print(f"Loaded model from {model_filename}")
except FileNotFoundError:
    print("Error: Model file not found.")

# Evaluate the k-NN model
y_pred = loaded_model.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy (k-NN):", accuracy)
print("Classification Report (k-NN):\n", classification_report(y_val, y_pred))

# Perform cross-validation using stratified k-fold to ensure balanced evaluation
skf = StratifiedKFold(n_splits=5)
cv_scores = cross_val_score(loaded_model, X_parallel, y_parallel, cv=skf, n_jobs=4)
print(f"Stratified Cross-Validation Accuracy (k-NN): {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

# Profiling function to measure time for serial and parallel loading
def profile_data_loading():
    """
    Profiles the serial and parallel data loading processes.
    
    This function uses cProfile to compare the performance of loading data
    sequentially and in parallel.
    """
    print("Profiling serial data loading...")
    cProfile.run('load_data_serial()')
    
    print("\nProfiling parallel data loading...")
    cProfile.run('load_data_parallel()')

# Optional: Profile data loading for more detailed time analysis
# profile_data_loading()'''

#-----------------------------------------------------------------------------#

'''import os
import cv2
import numpy as np
import time
import cProfile
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.preprocessing import LabelEncoder
from joblib import dump, load
from concurrent.futures import ThreadPoolExecutor

# Paths and parameters
dataset_dir = 'face_dataset'
img_height, img_width = 224, 224
model_filename = 'face_recognition_knn_model_with_modifications.joblib'
label_encoder_filename = 'label_encoder.joblib'  # Save the LabelEncoder to a file

# Check if the model file exists; if so, delete it
if os.path.exists(model_filename):
    os.remove(model_filename)
    print(f"Existing model file '{model_filename}' found and deleted.")

def extract_hog_features(img_path):
    """
    Extracts Histogram of Oriented Gradients (HOG) features from an image and adds Gaussian noise.
    
    Parameters:
    img_path (str): Path to the image file.
    
    Returns:
    np.ndarray: HOG features with Gaussian noise added.
    """
    img = cv2.imread(img_path)
    if img is not None:
        img = cv2.resize(img, (img_width, img_height))
        img_gray = rgb2gray(img)
        hog_features, _ = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                              orientations=9, visualize=True)
        noise = np.random.normal(0, 0.1, hog_features.shape)
        return hog_features + noise
    return None

def load_image_paths():
    """
    Loads image paths and their corresponding labels from the dataset directory.
    
    Returns:
    list: List of tuples containing image paths and their labels.
    """
    img_paths = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_paths.append((os.path.join(label_path, img_name), label))
    return img_paths

def load_data_parallel():
    """
    Loads the dataset and extracts HOG features in parallel for faster processing.
    
    Returns:
    np.ndarray: Feature vectors extracted from the images.
    np.ndarray: Corresponding labels for the images.
    """
    img_paths = load_image_paths()
    data = []
    labels = []
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        features = list(executor.map(extract_hog_features, [img_path for img_path, _ in img_paths]))
    
    for feature, (_, label) in zip(features, img_paths):
        if feature is not None:
            data.append(feature)
            labels.append(label)
    
    return np.array(data), np.array(labels)

# Load data with parallel processing
X_parallel, y_parallel = load_data_parallel()

# Convert string labels to numeric values using LabelEncoder
label_encoder = LabelEncoder()
y_parallel_encoded = label_encoder.fit_transform(y_parallel)  # Transform labels

# Save the LabelEncoder to a file for later use
dump(label_encoder, label_encoder_filename)
print(f"LabelEncoder saved as {label_encoder_filename}")

# Stratified split with numeric labels
X_train, X_val, y_train, y_val = train_test_split(X_parallel, y_parallel_encoded, test_size=0.3, random_state=42, stratify=y_parallel_encoded)

# Data Augmentation for model generalization
datagen = ImageDataGenerator(
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.4,
    channel_shift_range=10.0,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)

# Set up parameter grid for GridSearchCV
param_grid = {
    'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15],
    'weights': ['uniform', 'distance'],
    'p': [1, 2]
}

# Use GridSearchCV with numeric labels
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_train, y_train)

# Save the best model after training
best_clf = grid_search.best_estimator_
dump(best_clf, model_filename)
print(f"Model saved as {model_filename}")

# Optional: Load model if saved previously
try:
    loaded_model = load(model_filename)
    print(f"Loaded model from {model_filename}")
except FileNotFoundError:
    print("Error: Model file not found.")

# Evaluate the model
y_pred = loaded_model.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy (k-NN):", accuracy)
print("Classification Report (k-NN):\n", classification_report(y_val, y_pred, target_names=label_encoder.classes_))

# Perform cross-validation using StratifiedKFold
skf = StratifiedKFold(n_splits=5)
cv_scores = cross_val_score(loaded_model, X_parallel, y_parallel_encoded, cv=skf, n_jobs=4)
print(f"Stratified Cross-Validation Accuracy (k-NN): {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

# Inverse transform predictions if needed for further analysis or reporting
y_pred_labels = label_encoder.inverse_transform(y_pred)
print("Predicted Labels (in original format):", y_pred_labels)'''

####################################################################################

'''import os
import cv2
import numpy as np
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.preprocessing import LabelEncoder
from joblib import dump, load
from concurrent.futures import ThreadPoolExecutor

# Paths and parameters
dataset_dir = 'face_dataset'
img_height, img_width = 224, 224
model_filename = 'face_recognition_knn_model_with_modifications.joblib'

# Check if the model file exists; if so, delete it
if os.path.exists(model_filename):
    os.remove(model_filename)
    print(f"Existing model file '{model_filename}' found and deleted.")

def extract_hog_features(img_path):
    """
    Extracts Histogram of Oriented Gradients (HOG) features from an image and adds Gaussian noise.
    
    Parameters:
    img_path (str): Path to the image file.
    
    Returns:
    np.ndarray: HOG features with Gaussian noise added.
    """
    img = cv2.imread(img_path)
    if img is not None:
        img = cv2.resize(img, (img_width, img_height))
        img_gray = rgb2gray(img)
        hog_features, _ = hog(img_gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), 
                              orientations=9, visualize=True)
        noise = np.random.normal(0, 0.1, hog_features.shape)
        return hog_features + noise
    return None

def load_image_paths():
    """
    Loads image paths and their corresponding labels from the dataset directory.
    
    Returns:
    list: List of tuples containing image paths and their labels.
    """
    img_paths = []
    for label in os.listdir(dataset_dir):
        label_path = os.path.join(dataset_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_paths.append((os.path.join(label_path, img_name), label))
    return img_paths

def load_data_parallel():
    """
    Loads the dataset and extracts HOG features in parallel for faster processing.
    
    Returns:
    np.ndarray: Feature vectors extracted from the images.
    np.ndarray: Corresponding labels for the images.
    """
    img_paths = load_image_paths()
    data = []
    labels = []
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        features = list(executor.map(extract_hog_features, [img_path for img_path, _ in img_paths]))
    
    for feature, (_, label) in zip(features, img_paths):
        if feature is not None:
            data.append(feature)
            labels.append(label)
    
    return np.array(data), np.array(labels)

# Load data with parallel processing
X_parallel, y_parallel = load_data_parallel()

# Convert string labels to numeric values
label_encoder = LabelEncoder()
y_parallel_encoded = label_encoder.fit_transform(y_parallel)  # Transform labels

# Ensure y_parallel_encoded is 1D (apply ravel here)
y_parallel_encoded = y_parallel_encoded.ravel()  # Or use .flatten()

# Stratified split with numeric labels
X_train, X_val, y_train, y_val = train_test_split(X_parallel, y_parallel_encoded, test_size=0.3, random_state=42, stratify=y_parallel_encoded)

# Data Augmentation for model generalization
datagen = ImageDataGenerator(
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.4,
    channel_shift_range=10.0,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)

# Set up parameter grid for GridSearchCV
param_grid = {
    'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15],
    'weights': ['uniform', 'distance'],
    'p': [1, 2]
}

# Use GridSearchCV with numeric labels
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_train, y_train)

# Save the best model after training
best_clf = grid_search.best_estimator_
dump(best_clf, model_filename)
print(f"Model saved as {model_filename}")

# Optional: Load model if saved previously
try:
    loaded_model = load(model_filename)
    print(f"Loaded model from {model_filename}")
except FileNotFoundError:
    print("Error: Model file not found.")

# Evaluate the model
y_pred = loaded_model.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy (k-NN):", accuracy)
print("Classification Report (k-NN):\n", classification_report(y_val, y_pred, target_names=label_encoder.classes_))

# Perform cross-validation using StratifiedKFold
skf = StratifiedKFold(n_splits=5)
cv_scores = cross_val_score(loaded_model, X_parallel, y_parallel_encoded, cv=skf, n_jobs=4)
print(f"Stratified Cross-Validation Accuracy (k-NN): {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

# Inverse transform predictions if needed for further analysis or reporting
y_pred_labels = label_encoder.inverse_transform(y_pred)
print("Predicted Labels (in original format):", y_pred_labels)'''

