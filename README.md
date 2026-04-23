\#  Handwritten Digit Classification using CNN (MNIST)



\##  Objective



This project builds a Convolutional Neural Network (CNN) to classify handwritten digits (0–9) using the MNIST dataset. It demonstrates end-to-end deep learning workflow including data preprocessing, model training, and evaluation.



\---



\##  Dataset Description



The MNIST dataset is a widely used benchmark dataset in deep learning.



\* Training Set: 60,000 images

\* Test Set: 10,000 images

\* Image Size: 28 × 28 pixels

\* Color Format: Grayscale

\* Pixel Range: 0–255 (normalized to 0–1)



\---



\##  Technologies Used



\* Python 

\* TensorFlow / Keras

\* NumPy

\* Scikit-learn



\---



\##  Project Workflow



\###  Data Loading



\* Loaded dataset directly from TensorFlow

\* Used built-in MNIST dataset



\###  Data Preprocessing



\* Normalized pixel values (0–255 → 0–1)

\* Reshaped images to (28, 28, 1) for CNN compatibility



\###  Model Development



CNN architecture includes:



\* Convolutional Layers (feature extraction)

\* Max Pooling Layers (dimensionality reduction)

\* Fully Connected Layers (classification)

\* Output Layer with Softmax activation



\###  Model Training



\* Optimizer: Adam

\* Loss Function: Sparse Categorical Crossentropy

\* Epochs: 5

\* Batch Size: 64



\###  Model Evaluation



Evaluated using:



\*  Accuracy

\*  Classification Report

\*  Confusion Matrix



\---



\##  Output Results



\###  Accuracy



Model achieves high accuracy (\~98–99%) on test data.



\###  Classification Report



Shows precision, recall, and F1-score for each digit class.



\###  Confusion Matrix



Displays prediction performance across all classes.



\---



\##  How to Run the Project



\### Step 1: Install Dependencies



```bash

pip install tensorflow numpy scikit-learn

```



\### Step 2: Run the Script



```bash

python your\_script\_name.py

```



\---



\##  Project Structure



```

├── mnist\_cnn.py

├── README.md

```



\---



\##  Key Learnings



\* Understanding CNN architecture

\* Image preprocessing techniques

\* Model evaluation using multiple metrics

\* Working with TensorFlow datasets



\---



\##  Future Improvements



\* Add dropout layers to reduce overfitting

\* Hyperparameter tuning

\* Visualize predictions

\* Deploy model using Flask or FastAPI



\---



\##  Conclusion



This project successfully demonstrates how CNNs can be used for image classification tasks with high accuracy using a simple and efficient architecture.



\---



\##  Author



\*\*Anusha Manikonda\*\*

DevOps Engineer | Transitioning to AI/ML 



\---



