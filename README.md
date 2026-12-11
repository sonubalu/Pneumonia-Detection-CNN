# Pneumonia Detection Using a Convolutional Neural Network (CNN)

**Author:** Sonu Sujatha Balasubramanian

## Project overview

This educational deep-learning project uses a Convolutional Neural Network (CNN) to classify children's chest X-ray images into two categories:

- **NORMAL** — an image labelled as normal.
- **PNEUMONIA** — an image labelled as pneumonia.

The project covers image-data loading and preprocessing, data augmentation, CNN model development, model training, and evaluation using a held-out test set.

> **Medical-use disclaimer:** This is an educational project only. It is not a medical device or a clinically validated diagnostic system and must not be used to diagnose patients or make healthcare decisions. Medical images must be interpreted by qualified healthcare professionals.

## Dataset

The notebook downloads the **Chest X-Ray Images (Pneumonia)** dataset using KaggleHub:

- **Dataset:** [Chest X-Ray Images (Pneumonia) on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Download identifier used in the notebook:** `paultimothymooney/chest-xray-pneumonia`
- **Classes:** `NORMAL` and `PNEUMONIA`

The notebook's dataset description states that the collection contains 5,863 X-ray images from children aged 1–5 years at Guangzhou Women and Children's Medical Center in China. Please refer to the original Kaggle page for the dataset's full description, provenance, licensing, and permitted use.

### Data split used by the notebook

The notebook takes an 80/20 training-validation split from the dataset's `train` folder and uses the separate `test` folder for final evaluation.

| Split | Number of images |
|---|---:|
| Training | 4,173 |
| Validation | 1,043 |
| Test | 624 |
| **Total used in these splits** | **5,840** |

The test set contains 234 `NORMAL` images and 390 `PNEUMONIA` images, as shown by the notebook's classification report.

## Technologies and libraries

The notebook uses:

- Python
- TensorFlow and Keras
- OpenCV (`cv2`)
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- KaggleHub

The notebook also imports Pandas, although the main image-classification workflow does not appear to rely on it.

## Project workflow

1. **Download the dataset** — KaggleHub downloads the chest X-ray dataset.
2. **Load the images** — TensorFlow loads images from the class folders.
3. **Preprocess the images** — images are loaded in grayscale and resized to **128 × 128** pixels.
4. **Create data splits** — the training folder is split into training and validation subsets using an 80/20 split; the separate test folder is kept for final evaluation.
5. **Normalize pixel values** — pixel values are divided by 255, scaling them to the range **0–1**.
6. **Apply data augmentation** — the notebook configures image rotation, zoom, width and height shifts, and horizontal flipping.
7. **Build the CNN** — convolution, batch normalization, max pooling, dropout, flattening, and dense layers are used to learn image features and classify the images.
8. **Train the model** — the model is trained for 12 epochs using RMSprop and binary cross-entropy. `ReduceLROnPlateau` adjusts the learning rate when validation accuracy stops improving.
9. **Evaluate the model** — the notebook evaluates test loss and accuracy and produces a classification report, confusion matrix, and examples of correctly and incorrectly classified images.

## Model architecture

The model is a Keras `Sequential` CNN. Its main components, in order, are:

| Component | Configuration |
|---|---|
| Input | 128 × 128 × 1 grayscale image |
| Convolution blocks | Five `Conv2D` layers with 32, 64, 64, 128, and 256 filters |
| Convolution activation | ReLU |
| Regularization / stabilization | Dropout and Batch Normalization |
| Downsampling | `MaxPooling2D` |
| Feature flattening | `Flatten` |
| Fully connected layer | 128 units with ReLU |
| Output layer | 1 unit with sigmoid activation |
| Loss function | Binary cross-entropy |
| Optimizer | RMSprop |
| Training duration | 12 epochs |
| Batch size | 32 |

The model summary in the notebook reports **951,489 total parameters**, of which 950,401 are trainable and 1,088 are non-trainable.

## Results

The notebook evaluates the trained model on **624 test images**.

| Metric | Result |
|---|---:|
| Test accuracy | **86.54%** |
| Test loss | **0.3835** |
| Precision — NORMAL | 0.76 |
| Recall — NORMAL | 0.95 |
| F1-score — NORMAL | 0.84 |
| Precision — PNEUMONIA | 0.96 |
| Recall — PNEUMONIA | 0.82 |
| F1-score — PNEUMONIA | 0.88 |

### Confusion matrix

The notebook reports the following confusion matrix. Rows are actual labels and columns are predicted labels.

| Actual class | Predicted NORMAL | Predicted PNEUMONIA |
|---|---:|---:|
| NORMAL | 222 | 12 |
| PNEUMONIA | 72 | 318 |

This means:

- 222 `NORMAL` images were correctly classified.
- 12 `NORMAL` images were classified as `PNEUMONIA`.
- 318 `PNEUMONIA` images were correctly classified.
- 72 `PNEUMONIA` images were classified as `NORMAL`.

The 72 pneumonia false negatives are an important limitation. In a medical context, failing to identify a pneumonia-labelled image could have serious consequences. Accuracy alone does not establish that a model is safe or clinically useful.

These are results reported by this notebook run; they are not independent or clinical validation results.

## Repository contents

A suggested repository structure is:

```text
Pneumonia-Detection-CNN/
├── pneumonia_sonu.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── models/
    └── pneumonia_cnn.keras
```

The notebook saves a trained model as `pneumonia_cnn.keras`. Include a model file only if you intend to share it and your repository size permits it. The notebook downloads the image dataset through KaggleHub when run, so the full image dataset does not need to be committed to GitHub.

**Note:** The uploaded notebook is named `pneumonia_sonu(1).ipynb`. For a cleaner repository, consider renaming it to `pneumonia_sonu.ipynb` before uploading.

## How to run the project

### 1. Clone the repository

Replace the repository URL below if you choose a different GitHub repository name.

```bash
git clone https://github.com/sonubalu/Pneumonia-Detection-CNN.git
cd Pneumonia-Detection-CNN
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install the dependencies

Install the libraries used by the notebook:

```bash
python -m pip install --upgrade pip
pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn kagglehub jupyter
```

TensorFlow installation requirements depend on your operating system, Python version, and hardware. If installation fails, consult the [official TensorFlow installation guide](https://www.tensorflow.org/install).

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `pneumonia_sonu.ipynb` and run the cells in order. The notebook uses KaggleHub to download the dataset. Kaggle authentication or setup may be required depending on your environment.

## Limitations and possible improvements

The notebook's own analysis notes that training accuracy reached approximately 96.5%, while test accuracy was 86.54%. This gap may indicate overfitting. The confusion matrix also shows 72 pneumonia-labelled test images classified as normal.

Possible future improvements include:

- Experimenting with different CNN architectures.
- Tuning the learning rate, batch size, and other training parameters.
- Reviewing data augmentation choices and class balance.
- Tracking precision, recall, F1-score, and confusion matrices in addition to accuracy.
- Testing the model on independent datasets.
- Seeking appropriate clinical and domain-expert review before considering any real-world application.

## Learning outcomes

This project provided practical experience with:

- Loading and exploring an image dataset.
- Resizing grayscale images and normalizing pixel values.
- Applying image data augmentation.
- Building and training a CNN with TensorFlow/Keras.
- Evaluating a binary classifier using accuracy, a classification report, and a confusion matrix.
- Interpreting model errors and considering overfitting and false negatives.

## Acknowledgements

The project uses the [Chest X-Ray Images (Pneumonia) dataset by Paul Mooney on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). Please review the dataset page for attribution and usage terms.
