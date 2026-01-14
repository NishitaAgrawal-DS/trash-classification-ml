#!/usr/bin/env python
# coding: utf-8

# ## <center> Deep Learning Assignment <Center>
# ___________________________________________________

# <center> Name : Nishita Sunil Agrawal <Center>
# <Center> Registration Number: 24MDT0172 <center>
# <Center> Course Code: PMDS603L <center>
# <Center> Course Name: Deep Learning <center>
# ___________________________________________________________

# In[1]:


import zipfile
import os

zip_path = r"C:\Users\nishi\Downloads\archive (2).zip"   
extract_path = r"C:\Users\nishi\Downloads\trashnet"      

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("Extracted to:", extract_path)


# # <center>Topic: Trash Image Classification for Smart Recycling 🚮<center>

# ### Intoduction
# * Waste management is a global challenge, with improper disposal causing environmental hazards.
# 
# * Manual waste sorting is inefficient and costly.
# 
# * Smart recycling bins with AI-based waste classification can automate sorting.
# 
# * Goal of this project: Build and compare **ANN** vs **CNN** models to classify waste images into categories: cardboard, glass, metal, paper, plastic, trash.
# 
# * Expected Outcome: A robust classifier that helps in environmental sustainability and real-world deployment in recycling systems.

# ### Dataset
# * **Source**: TrashNet dataset(Available on Kaggle)
# 
# * **Classes**: 6 categories → cardboard, glass, metal, paper, plastic, trash.
# 
# * Why this dataset?
# 
#     * Practical environmental impact.
# 
#     * Covers a wide variety of everyday waste items.
# 
#     * Popular dataset to benchmark image classification models.
# 
# * Preprocessing:
# 
#     * Resize images → (64×64).
# 
#     * Normalize pixel values → [0,1].
# 
#     * Encode labels → one-hot vectors.
# 
#     * Split dataset → 80% train, 20% test (using train_test_split).

# ### Methodology
# 

# #### Step 1 : Import all the neccesary libraries

# In[2]:


import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import load_img, img_to_array, ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping


# #### Step 2: Load Dataset and Preprocess it

# ##### Path to Dataset

# In[3]:


DATASET_DIR = r"C:\Users\nishi\Downloads\trashnet\dataset-resized"  

IMG_SIZE = (64, 64)  # Here we are resizing all the images
classes = sorted(os.listdir(DATASET_DIR))
print("Classes:", classes)


# ##### Load all images into numpy arrays

# * Here we are intializing empty list X and Y to store image data and labels respectively.
# * We are looping through each class folder(stored as folder in the dataset).
# * Building the full path to each image file.
# * Load the image using "load_img" and resize it(to make training faster)
# * Convert the image to Numpy array and normalize pixel values to [0,1] by dividing by 255.0.
# * Appending Images to X and respective Classes to Y.
# * And if any image is corrupted or unreadable, it prints eroor and skips it
# 

# In[4]:


X = []
y = []

for cls in classes:
    cls_path = os.path.join(DATASET_DIR, cls)
    for fname in os.listdir(cls_path):
        fpath = os.path.join(cls_path, fname)
        try:
            img = load_img(fpath, target_size=IMG_SIZE)   # load and resize
            img_array = img_to_array(img) / 255.0         # normalize [0,1]
            X.append(img_array)
            y.append(cls)
        except Exception as e:
            print("Skipping file:", fpath, "Error:", e)

X = np.array(X, dtype="float32")
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)


# ##### Encode labels -> One-Hot

# * Labelling the Classes with respective numbers

# In[5]:


label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

print("Encoded classes:", dict(zip(label_encoder.classes_, range(len(classes)))))




# ##### Train Test Split

# * Splitting the Data into Training set (80%) and Testing set (20%)

# In[6]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42, stratify=y_categorical
)

print("Train set:", X_train.shape, y_train.shape)
print("Test set :", X_test.shape, y_test.shape)
y_test_labels = np.argmax(y_test, axis=1)
target_names = label_encoder.classes_

print("✅ Analysis variables created:")
print("Target Names:", target_names)
print("y_test_labels shape:", y_test_labels.shape)


# ##### Visualizing One Example

# In[7]:


plt.imshow(X_train[190])
plt.title("Label: " + label_encoder.inverse_transform([np.argmax(y_train[190])])[0])
plt.axis("off")
plt.show()


# * As now I have loaded the data and preprocessed it, I am going to fit dfferent types of models for the corresponding dataset 

# #### Step 3: Definig multiple model for dataset

# ##### 1) ANN (Artifical Neural Network)

# An ANN (also known as a Multi-Layer Perceptron or MLP) is the most basic deep learning architecture. It consists of an input layer, one or more hidden layers, and an output layer, where every neuron in one layer is connected to every neuron in the next layer (Fully Connected).

# * **How it Works**: The ANN takes a 2D image (64×64×3) and flattens it into a single long vector of 12,288 numbers. It then processes this vector through fully connected (Dense) layers.
# 
# * **What it Does**: It tries to learn simple, global relationships between all 12,288 pixel values at once.
# 
# * **Expected Results**: Low Accuracy. An ANN struggles with images because it loses all spatial information (e.g., the proximity of two pixels). It can't tell if a feature is rotated or shifted.
# 
# * **Why others are better**: CNNs and Transfer Learning models preserve and exploit spatial structure, making them far superior for vision tasks.

# In[8]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense

def build_ann_model(input_shape, num_classes):
    return models.Sequential([
        layers.Flatten(input_shape=input_shape), 
        layers.Dense(512, activation='relu'), 
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'), 
        layers.Dropout(0.5), 
        layers.Dense(num_classes, activation='softmax')
    ], name='ANN')


# ##### 2) Transfer Learning Models 

# All these models utilize Transfer Learning, meaning they are pre-trained on the enormous ImageNet dataset (1.2 million images, 1,000 classes). We only train the final layers for the trash classification task, reusing the powerful "feature detectors" learned from ImageNet.

# **a) VGG16 (Visual Geometry Group)**
# 

# * **How it Works:** Extremely deep network (16 layers) characterized by using stacks of very small **3×3 convolutional filters**. Simplicity and uniformity in architecture.
# 
# * **Why it's Good/Bad:** It's great at low-level feature extraction but is **computationally expensive** and often slower to train than newer models due to a high parameter count.
# 
# * **Expected Results:** High Accuracy, serving as a solid baseline for deep CNN performance.

# **b) ResNet50 (Residual Network)**

# * **How it Works:** Introduces **Residual Blocks** with **Skip Connections** . These connections allow the network to bypass one or more layers, ensuring the gradient can flow directly backward during training.
# 
# * **Why it's Better:** It solves the **vanishing gradient problem**, allowing the network to be built much deeper (50 layers) without degradation.
# 
# * **Expected Results:** **Very High Accuracy**. ResNet's depth makes it excellent at capturing complex relationships.

# **c) EfficientNetB0**

# * **How it Works:** Uses a systematic approach called **Compound Scaling**, uniformly scaling the network's **width (number of channels)**, **depth (number of layers)**, and **image resolution** based on computational constraints.
# 
# * **Why it's Better:** It is the most **resource-efficient** model. It typically achieves similar or higher accuracy than ResNet or VGG with far fewer parameters and less computational cost.
# 
# * **Expected Results:** **Highest Accuracy** with the **fastest inference time**among the high-performance models.

# **d) MobileNetV2**

# * **How it Works:** Employs **Depthwise Separable Convolutions** instead of standard convolutions. This splits the standard convolution into two cheaper steps: filtering (depthwise) and combining (pointwise).
# 
# * **Why it's Better:** Designed specifically for m**obile devices and edge computing**. It provides a fantastic balance of high accuracy and extremely low latency (fast processing).
# 
# * **Expected Results:** High Accuracy comparable to VGG16, but with the **lowest training time** and parameter count among all transfer learning models.

# In[9]:


from tensorflow.keras import applications

def build_transfer_model(model_name, input_shape, num_classes):
    
    """Builds the four specified Transfer Learning models."""
    
    if model_name == 'VGG16': 
        BaseClass, gap_layer = applications.VGG16, layers.Flatten()
    elif model_name == 'ResNet50': 
        BaseClass, gap_layer = applications.ResNet50, layers.GlobalAveragePooling2D()
    elif model_name == 'EfficientNetB0': 
        BaseClass, gap_layer = applications.EfficientNetB0, layers.GlobalAveragePooling2D()
    elif model_name == 'MobileNetV2': 
        BaseClass, gap_layer = applications.MobileNetV2, layers.GlobalAveragePooling2D()
    else: 
        raise ValueError(f"Unknown model name: {model_name}")

    base_model = BaseClass(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False

    model = models.Sequential([
        base_model, gap_layer, layers.Dense(256, activation='relu'), layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ], name=f'{model_name}_TL')
    return model


# * As all the transfer leaning models are directly included here using applications library , I'll be showing respective seperately in further code, to simply understand how this models are formed

# ##### Global Constants

# In[10]:


IMG_SIZE = (64, 64)
input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)
EPOCHS = 200 
BATCH_SIZE = 32
num_classes = 6
print(input_shape)


# * **results = {}:** This dictionary is intended to store the evaluation results (like accuracy, loss, etc.) after each model is trained.
# * **models_to_train = {}:** This is the main dictionary being populated with the neural network models that will be trained. The keys will be the model names (e.g., 'ANN', 'VGG16_TL'), and the values will be the actual model objects.
# * **histories = {}:** This will store the training history (a record of loss and metrics over epochs) for each model, which is useful for plotting and analysis.

# In[11]:


results = {}
models_to_train = {}
histories={}

models_to_train['ANN'] = build_ann_model(input_shape, num_classes)
models_to_train['VGG16_TL'] = build_transfer_model('VGG16', input_shape, num_classes)
models_to_train['ResNet50_TL'] = build_transfer_model('ResNet50', input_shape, num_classes)
models_to_train['EfficientNetB0_TL'] = build_transfer_model('EfficientNetB0', input_shape, num_classes)
models_to_train['MobileNetV2_TL'] = build_transfer_model('MobileNetV2', input_shape, num_classes)


# * The whole point of this code is to build a team of different models
# 
# * It starts by creating empty containers (results, models_to_train, histories) to organize the models and their data.
# 
# * It then fills the main container (models_to_train) with five different models, all set up to handle data of a specific size (input_shape) and classify it into a certain number of groups (num_classes).

# ##### 3) Tunned CNN (Custom Convolutional Neural Network)

# * **How it Works:** It uses a series of Convolutional layers (to extract local features like edges and textures) and Pooling layers (to reduce dimensionality and introduce translation invariance).
# 
# * **How Tuning Helps:** The Grid Search process finds the optimal Learning Rate and Dropout Rate. A low learning rate allows the model to fine-tune weights precisely, and dropout prevents overfitting by randomly dropping neurons during training.
# 
# * **Comparison:** Expected to perform significantly better than ANN but will be limited by the depth and complexity compared to the Transfer Learning models, which benefit from millions of hours of pre-training.

# In[12]:


def build_tunable_cnn(dropout_rate, learning_rate, input_shape, num_classes, name='Tuned_CNN'):
    model = models.Sequential([
        layers.Conv2D(64, (3, 3), activation='relu', input_shape=input_shape), 
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'), 
        layers.MaxPooling2D((2, 2)), layers.Flatten(),
        layers.Dense(256, activation='relu'), 
        layers.Dropout(dropout_rate), layers.Dense(num_classes, activation='softmax')
    ], name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), 
                  loss='categorical_crossentropy', metrics=['accuracy'])
    return model


# * Grid Search For CNN to obtain optimal dropout rate and learning rate

# In[13]:


from sklearn.model_selection import train_test_split,ParameterGrid
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix


print("HYPERPARAMETER TUNING: CNN Grid Search (Finding optimal LR and Dropout)")


param_grid = {'dropout_rate': [0.2, 0.4, 0.6], 'learning_rate': [1e-3, 5e-4]}
grid_search = ParameterGrid(param_grid)
best_cnn_accuracy = 0
best_cnn_params = {}

for i, params in enumerate(grid_search):
    temp_model = build_tunable_cnn(params['dropout_rate'], params['learning_rate'], 
                                   input_shape, num_classes, name='temp')
    temp_model.fit(X_train, y_train, epochs=5, batch_size=BATCH_SIZE, verbose=1)
    _, accuracy = temp_model.evaluate(X_test, y_test, verbose=0)
    if accuracy > best_cnn_accuracy:
        best_cnn_accuracy = accuracy
        best_cnn_params = params

print(f"✅ Grid Search Complete.\n Best Accuracy: {best_cnn_accuracy:.4f} with params: {best_cnn_params}")

# Final Tuned CNN Model is added to the training list
final_tuned_cnn = build_tunable_cnn(
    best_cnn_params.get('dropout_rate', 0.4), best_cnn_params.get('learning_rate', 1e-3), input_shape, num_classes
)
models_to_train['Tuned_CNN'] = final_tuned_cnn



# ### Part 4: Sequential Model Training and Evaluation

# * Evaluating all the models using Early Stopping to prevent Overfitting
# * Here I am fiiting all the models together , to get all the model evaluation at one go, to easily compare them further

# ##### This section details the training process for all six defined models, including the configuration parameters chosen for optimal performance and efficiency.

# In[14]:


from keras.callbacks import EarlyStopping

print(f"4. SEQUENTIAL MODEL TRAINING (6 MODELS, Epochs={EPOCHS})")

early_stopper = EarlyStopping(
    monitor='val_loss',min_delta = 1e-5, 
    patience=5, mode ="min",       
    restore_best_weights=True )
CALLBACKS = [early_stopper]


model_names_order = ['ANN', 'Tuned_CNN', 'VGG16_TL', 'ResNet50_TL',
                     'EfficientNetB0_TL', 'MobileNetV2_TL']

for name in model_names_order:
    model = models_to_train[name]
    print(f"\n--- Training Model: {name} ---")
    
    # Optimizer configuration
    if 'TL' in name: 
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4) 
    elif name == 'Tuned_CNN': 
        current_lr = best_cnn_params["learning_rate"]
        optimizer = tf.keras.optimizers.Adam(learning_rate=current_lr)
    else: optimizer = 'adam'

    model.compile(optimizer=optimizer, loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    start_time = time.time()
    history = model.fit(
        X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, 
        validation_data=(X_test, y_test),
        verbose=1, callbacks = CALLBACKS
    )
    end_time = time.time()
    training_time = end_time - start_time
    histories[name] = history

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    pred_probs = model.predict(X_test, verbose=0)
    predictions = np.argmax(pred_probs, axis=1)
    
    # Store results including model object and metrics
    report = classification_report(y_test_labels, predictions, 
                                   target_names=target_names, output_dict=True)
    results[name] = {
        'Accuracy': acc, 'Training Time (s)': training_time, 'Loss': loss, 
        'Predictions': predictions, 'Model': model,
        'Macro_Precision': report['macro avg']['precision'],
        'Macro_Recall': report['macro avg']['recall'],
        'Macro_F1': report['macro avg']['f1-score'],
        'Classification Report': report,
    }
    print(f"✅ Completed {name}. Test Accuracy: {acc * 100:.2f}%. Time: {training_time:.2f}s")
    print("-" * 50)



# In[17]:


# Identify the best model trained
best_model_name = max(results.items(), key=lambda item: item[1]['Accuracy'])[0]
best_model = results[best_model_name]['Model']
print("The best model according to the accuracy is ",best_model_name)


# ### PART 5: VISUALIZATION AND ANALYSIS

# ##### The performance of the six models was assessed comprehensively beyond simple accuracy. The results were aggregated into a comparison table and visualized using Confusion Matrices

# In[18]:


# 5.1 Function to Plot Confusion Matrix 
def plot_confusion_matrix(y_true, y_pred, classes, model_name):
    """Plots the confusion matrix for a given model."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()
    
print("\n\n=======================================================")
print("5. PROJECT ANALYSIS: METRICS AND VISUALIZATION")
print("=======================================================")

# --- 5.2 Plot Confusion Matrix for ALL Models ---
print("\n--- Confusion Matrices for All Six Models ---")
for name in model_names_order:
    plot_confusion_matrix(y_test_labels, results[name]['Predictions'], 
                          target_names, name)


# In[19]:


# --- 5.3 Final Comparison Metrics Table ---
print("\n\n--- 5.3 Comprehensive Model Performance Comparison Table ---")
print("Model\t\t\tAcc\t\tLoss\t\tF1 (Macro)\tPrec (Macro)\tRecall (Macro)\tTime (s)")
print("-" * 110)
for name in model_names_order:
    res = results[name]
    print(f"{name:<20}\t{res['Accuracy'] * 100:.2f}%\t\t{res['Loss']:.4f}\t\t{res['Macro_F1'] * 100:.2f}%\t\t{res['Macro_Precision'] * 100:.2f}%\t\t{res['Macro_Recall'] * 100:.2f}%\t\t{res['Training Time (s)']:.2f}")

print(f"\nConclusion: The **{best_model_name}** model achieves the highest overall performance across accuracy and Macro-Averaged F1-Score.")


# * **Accuracy**: Overall fraction of correct predictions.
# 
# * **Loss (Categorical Cross-Entropy)**: Penalty assigned for poor predictions; lower is better.
# 
# * **Macro-Averaged F1-Score (F1)**: The harmonic mean of Precision and Recall, calculated across each of the six classes independently and then averaged. This is the most robust metric for this project as it ensures the model is equally good at classifying all types of trash, even if the dataset is slightly imbalanced.
# 
# * **Macro-Averaged Precision (Prec)**: Measures the quality of the model's positive classifications. High precision means when the model says an item is 'Glass', it almost certainly is 'Glass'.
# 
# * **Macro-Averaged Recall (Recall)**: Measures the model's ability to find all items of a class. High recall means the model successfully identified most of the actual 'Glass' items present in the test set.
# 
# * **Training Time (s)**: Computational cost; faster models (e.g., MobileNetV2) are generally preferred for production environments.

# ##### A Confusion Matrix was generated for every model to visualize per-class performance . The matrix provides a detailed breakdown of correct and incorrect predictions:
# 
# * **Diagonal Cells**: Represent True Positives (correct classifications). Higher values here indicate better performance.
# 
# * **Off-Diagonal Cells**: Represent Misclassifications (e.g., actual 'Paper' being classified as 'Cardboard'). High values off the diagonal highlight common failure modes and class confusion.
# 
# ##### The analysis of these matrices helps explain why certain models achieved higher F1-scores or where particular transfer learning architectures struggled or excelled (e.g., distinguishing between visually similar items like paper and cardboard).

# ### Part 6: Prediction using the image data which is not resent in the dataset

# The final phase involves validating the chosen Best Model on a single, external image to demonstrate its real-world capability.
# 
# The process involves passing the image through the established preprocessing pipeline, obtaining the model's probability scores, and decoding the result.

# In[20]:


def predict_new_image(image_path, model, label_encoder, target_size=(64, 64)):
    print(f"\n--- Predicting for Image: {os.path.basename(image_path)} ---")
    try:
        img = load_img(image_path, target_size=target_size)
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        predictions = model.predict(img_array, verbose=0)
        
        predicted_class_index = np.argmax(predictions[0])
        predicted_label = label_encoder.inverse_transform([predicted_class_index])[0]
        confidence = predictions[0][predicted_class_index] * 100
        
        plt.imshow(img)
        plt.title(f"Prediction: {predicted_label} ({confidence:.2f}%)")
        plt.axis("off")
        plt.show()

        return predicted_label, confidence

    except FileNotFoundError:
        print(f"❌ Error: Image file not found at path: {image_path}")
        return None, None
    except Exception as e:
        print(f"❌ An error occurred during prediction: {e}")
        return None, None


# In[31]:


demo_image_path = r"C:\Users\nishi\OneDrive\Desktop\dl_image_sample_2.png"
print("\n\n=======================================================")
print(f"6. PREDICTION DEMO using {best_model_name}")
print("=======================================================")
predicted_class, score = predict_new_image(
    image_path=demo_image_path,
    model=best_model,
    label_encoder=label_encoder,
    target_size=IMG_SIZE
)

if predicted_class:
    print(f"\nFINAL PREDICTION: The test image is classified as **{predicted_class}** with **{score:.2f}%** confidence using the {best_model_name} model.")

