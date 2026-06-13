
# **Music Recognition using 1D Convolutional Neural Networks (CNN)** 🎵

This project focuses on classifying music into genres or categories using deep learning techniques. The primary model employed is a 1D Convolutional Neural Network (CNN), trained and tested on feature-extracted datasets to achieve state-of-the-art performance. 🚀

---

## **Table of Contents** 🗂️
- [**Music Recognition using 1D Convolutional Neural Networks (CNN)** 🎵](#music-recognition-using-1d-convolutional-neural-networks-cnn-)
  - [**Table of Contents** 🗂️](#table-of-contents-️)
  - [**Overview** 📖](#overview-)
  - [**Dataset** 📂](#dataset-)
  - [**Project Workflow** 🛠️](#project-workflow-️)
  - [**Requirements** 📦](#requirements-)
  - [**How to Run** ▶️](#how-to-run-️)
  - [**Results** 🏆](#results-)
  - [**Future Work** 🔮](#future-work-)

---

## **Overview** 📖
Music recognition is a fascinating field with applications in recommendation systems, music analysis, and entertainment. This project involves:
- 🎧 Extracting audio features from music files.
- 🧠 Using CNNs to classify music based on feature maps.
- 📊 Visualizing the training process and results.

---

## **Dataset** 📂
The dataset consists of 100 music files, each approximately 3 minutes long. Features were extracted to create a structured dataset for training and evaluation.

---

## **Project Workflow** 🛠️
1. **Feature Extraction**: Audio features are extracted using standard libraries and saved in a suitable format for CNN input.
2. **Model Development**:
   - CNN model defined and trained for classification.
   - Various CNN architectures tested to find the best-performing model.
3. **Evaluation**:
   - Models evaluated based on accuracy, loss, and confusion matrix.
   - Visualizations generated for training progress and performance metrics.

---

## **Requirements** 📦
Install the required packages.
Key dependencies include:
- 🐍 Python 3.8+
- 🔥 PyTorch
- 📈 NumPy
- 📉 Matplotlib
- 🎼 Librosa

---

## **How to Run** ▶️
1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd machine_learning_project
   ```
2. Prepare the dataset and place it in the appropriate folder.
3. Run the Jupyter notebooks or scripts for training and evaluation:
   ```bash
   jupyter notebook music_shazam_final_project.ipynb
   ```
4. For pre-trained models, navigate to the `run/` folder and load the weights in `best_model.pth`.

---

## **Results** 🏆
- The final CNN model achieved a test accuracy of **74.47%**, demonstrating significant improvements compared to naive implementations. 🌟
- Training metrics and visualizations are provided for clarity:
  - 📉 Loss curves
  - 📈 Accuracy over epochs
  - 🗂️ Confusion matrices

---

## **Future Work** 🔮
- 🌌 Explore transfer learning with pre-trained models such as ResNet or EfficientNet.
- 🌍 Test on larger and more diverse datasets.
- ⏱️ Implement real-time music recognition with streaming data.

---

**License:** This project is licensed under the MIT License.
