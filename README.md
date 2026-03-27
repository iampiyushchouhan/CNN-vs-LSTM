# Deep Learning Bake-Off: A Comparative Analysis of 2D CNN vs. BiLSTM on CIFAR-10

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> **🔄 Want to use a different dataset?** While this project is configured for the CIFAR-10 image dataset out-of-the-box, the architecture is highly adaptable! You can easily swap in any other image dataset (like Kaggle competitions, medical scans, or custom folders of images) just by updating the data-loading step in the code.

## 💡 The Core Concept: How These AI Brains Work

This project is a face-off between two fundamentally different types of neural networks to see how they handle the exact same task: looking at an image and figuring out what is inside it.

* **2D CNN (The Visual Scanner):** This is the industry standard for Computer Vision. It acts like a sliding magnifying glass, scanning the image to look for spatial patterns like straight edges, curves, and specific colors. It combines these local shapes to eventually recognize a "dog's ear" or a "car tire."
* **BiLSTM (The Sequence Reader):** Long Short-Term Memory networks are actually designed to read text or time-series data, not images. To make this work, we chop the image up into horizontal rows. The BiLSTM reads the image row-by-row, from top-to-bottom *and* bottom-to-top simultaneously, trying to "remember" the sequence of pixels well enough to guess the object. It is a highly creative, non-traditional approach to image classification.

---

## 📌 Project Objective

The core objective is to design, implement, and rigorously evaluate a **standard computer vision approach (2D CNN)** against an **adapted sequence modeling approach (Bidirectional LSTM)**, fulfilling specific project lifecycle requirements:

1.  **Dataset Identification & Justification.**
2.  **Data Understanding & Complex Preprocessing.**
3.  **Model Architecture Design & Implementation.**
4.  **Performance Evaluation using Extensive Metrics** (Training History, Confusion Matrices, ROC/AUC Curves).

---

## 📊 1. Dataset Overview (Task 1 & 2)

**Dataset:** CIFAR-10 (Canadian Institute For Advanced Research)
* **Source:** [Kaggle](https://www.kaggle.com/c/cifar-10) or via `keras.datasets.cifar10`.
* **Task Type:** Multi-class Image Classification.
* **Total Samples:** 60,000 color images (32x32 pixels).
* **Split:** 50,000 Training, 10,000 Testing.
* **Classes (10):** Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck.

### Data Preprocessing Pipeline
* **Normalization:** All pixel values were scaled from the standard [0, 255] range to [0.0, 1.0]. This stabilizes gradient updates and speeds up training convergence.
* **Label Encoding:** Integer labels were converted to One-Hot Encodings (categorical format) to allow for 10-class probability outputs.
* **Train-Validation Split:** A further 20% of the training set was withheld specifically for validation during training to monitor overfitting.
* **Sequential Conversion (for LSTM):** Specifically for the BiLSTM, 3D images (32, 32, 3) were reshaped into 2D sequences (32 timesteps, where each timestep contains 96 features).

---

## 🧠 2. Model Architectures (Task 3)

We implemented two distinct models to approach this problem. Both models are trained for 10 epochs using the **Adam optimizer** (LR=0.001) and **Categorical Crossentropy loss**.

| Model Type | Primary Functionality | Architectural Summary |
| :--- | :--- | :--- |
| **2D CNN** | Standard CV. Extracts local, spatial features. | `Conv2D(32)` -> `MaxPool` -> `Conv2D(64)` -> `MaxPool` -> `Flatten` -> `Dense(128)` -> `Dropout(0.5)` -> `Dense(10)` |
| **Bidirectional LSTM** | Sequence Modeling adapted for images. | `Reshape` (Images to Rows) -> `Bidirectional(LSTM(128))` -> `Dropout(0.5)` -> `Dense(64)` -> `Dense(10)` |

### Architectural Justification
* **CNN:** We chose a two-stage convolutional approach. The first layer detects simple features like edges/textures; the second merges these into more complex object shapes. MaxPooling reduces dimensionality. Dropout (0.5) is critical on image datasets to prevent overfitting the limited features. Softmax provides class probabilities.
* **BiLSTM:** We utilized a creative approach treating images as "sequences of pixel rows." We upgraded to a *Bidirectional* LSTM so the network processes the image from top-to-bottom *and* bottom-to-top simultaneously, maximizing context capture. A small dense layer is added before the final 10-way softmax output.

---

## 📈 3. Performance & Evaluation (Task 4)

We present a detailed comparison of the models across multiple metrics.

### 3.1 Overall Metrics Summary
The metrics show a clear victory for the traditional Computer Vision approach.

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **2D CNN** | **~71%** | **~71%** | **~71%** | **~71%** |
| **BiLSTM** | ~56% | ~57% | ~56% | ~56% |

### 3.2 Training History Analysis (Loss & Accuracy)

We monitor Loss and Accuracy over 10 epochs for both models to understand convergence behavior.

#### BiLSTM Training History
The BiLSTM graphs show classic behavior for a sub-optimal architecture for the task. The validation loss and accuracy (blue lines) flatten out around Epoch 6, while training loss continues to drop. This indicates the model is struggling to generalize and is beginning to overfit. Its peak validity is below 60%.

![BiLSTM Loss & Accuracy](BiLSTM%20loss%20Accuracy.png)

#### 2D CNN Training History
The 2D CNN converges rapidly. Both validation loss and validation accuracy (blue lines) track closely with the training lines (red), indicating healthy generalization. It surpasses 70% validation accuracy by epoch 9, showcasing superior visual feature extraction over the sequence model.

![2D CNN Loss & Accuracy](CNN%20loss%20accuracy.png)

### 3.3 Fine-Grained Analysis (Confusion Matrices)

The Confusion Matrices allow us to pinpoint exactly *where* models are getting confused. A dark diagonal line is ideal, showing high correct classifications (Actual == Predicted).

#### BiLSTM Confusion Matrix Analysis
The BiLSTM has numerous "clouds" of off-diagonal points, indicating it frequently confuses similar objects. For example:
* **Cat (Actual) vs. Dog (Predicted):** It misclassified a significant number of actual cats as dogs (215 misclassifications).
* **Cat (Actual) vs. Frog/Bird/Deer (Predicted):** It struggled to capture the distinct textures of small animals using row-by-row sequence processing.

![BiLSTM Confusion Matrix](BILSTM%20confusion.png)

#### 2D CNN Confusion Matrix Analysis
The CNN has much stronger diagonal definitions. It clearly captures object boundaries better.
* **Strengths:** Excellent at distinguishing distinct vehicle shapes (Airplane, Automobile, Ship) and specific animal textures (Frog).
* **Weaknesses:** Even the CNN struggled with highly similar concepts, such as confusing Automobiles and Trucks (126 actual trucks predicted as automobiles).

![2D CNN Confusion Matrix](CNN%20confusion.png)

### 3.4 Model Discrimination Power (Multi-class ROC Curves & AUC)

The Receiver Operating Characteristic (ROC) curve plots the True Positive Rate vs. False Positive Rate. A higher Area Under the Curve (AUC) indicates better ability to separate classes.

#### Multi-class ROC - BiLSTM
The BiLSTM results show curves clustered in the middle of the graph. The overall AUC is around 0.90 for many classes (e.g., Cat AUC = 0.86), which is respectable but visually less distinct. The curves take longer to reach the top-left corner.

![Multi-class ROC - BiLSTM](BILSTM%20ROC.png)

#### Multi-class ROC - 2D CNN
The 2D CNN curves show much better discriminatory power. The lines are "tighter" to the top-left corner. We see near-perfect separation for many classes (Automobile AUC = 0.98, Ship AUC = 0.98, Frog AUC = 0.97). The lowest AUC is 0.91 (Cat), which is still higher than most BiLSTM scores. This graph visually confirms the CNN's robust performance.

![Multi-class ROC - 2D CNN](CNN%20ROC.png)

---

## 🏆 Conclusion

This project successfully implemented and compared two distinct Deep Learning approaches to the CIFAR-10 image classification challenge.

Our rigorous evaluation definitively concludes that **the 2D Convolutional Neural Network (CNN) is significantly superior to the Bidirectional LSTM** for this specific Computer Vision task. The CNN achieved higher accuracy, showed cleaner convergence, and demonstrated nearly perfect discrimination capability (AUC > 0.97) for several object classes.

While the BiLSTM approach proved an interesting sequential interpretation of images, it ultimately failed to capture the intrinsic visual features necessary to separate visually similar animal classes (Cat/Dog).

---
### 🏆 Contributors

<div align="center">

<h3>👤 Author</h3>

<a href="https://github.com/iampiyushchouhan">
  <img src="https://github.com/iampiyushchouhan.png" alt="Piyush's Profile" width="120" style="border-radius: 50%;"/>
</a>

<p><strong>Piyush Chouhan</strong></p>
<h3>🆘 Need Help?</h3>

<a href="https://github.com/iampiyushchouhan/CNN-vs-LSTM/issues">
  <img src="https://img.shields.io/badge/GitHub-Issues-red?style=for-the-badge&logo=github" alt="GitHub Issues"/>
</a>
<a href="https://www.linkedin.com/in/iampiyushchouhan/">
  <img src="https://img.shields.io/badge/LinkedIn-Profile-blue?style=for-the-badge&logo=linkedin" alt="LinkedIn Profile"/>
</a>

<p></p>

</div>

