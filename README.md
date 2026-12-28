
# Household Waste Classification Using Deep Learning

## 1. Project Overview

Waste management is an important environmental challenge, particularly in communities where household waste is not consistently separated before disposal. Poor waste sorting makes recycling more difficult and increases the amount of recyclable material sent to landfills.

This project develops a deep learning-based image classification system that identifies household waste from images. It classifies waste into six categories: cardboard, glass, metal, paper, plastic, and trash.

The project applies computer vision and transfer learning to investigate how automated image classification can support waste identification and sorting. It also demonstrates an end-to-end machine learning workflow, from data exploration and model development to evaluation, API development, and Docker deployment.

## 2. Problem Statement

Manual waste sorting can be time-consuming and inconsistent. Materials such as glass, plastic, metal, and paper may also have similar visual characteristics, making classification difficult in certain situations.

An automated image classification system could assist in identifying waste categories and provide a foundation for smarter waste management applications.

The objective of this project is to develop and evaluate a deep learning model that can classify household waste images into six predefined categories.

## 3. Project Objectives

The main objectives are to:

- Explore and understand the distribution and characteristics of the TrashNet dataset.
- Prepare the image dataset for supervised learning.
- Develop a baseline convolutional neural network.
- Apply transfer learning using a pretrained MobileNetV3 Small architecture.
- Fine-tune the pretrained model to improve classification performance.
- Evaluate the final model using appropriate classification metrics.
- Develop a standalone image prediction pipeline.
- Export the model training workflow into a standalone Python script.
- Expose the trained model through a REST API using FastAPI.
- Containerize the application using Docker.

## 4. Dataset Description

The project uses the [TrashNet dataset](https://github.com/garythung/trashnet).

The dataset contains 2,527 images of household waste distributed across six categories.

### Class Distribution

| Waste Category | Number of Images |
|---|---:|
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |
| **Total** | **2,527** |

The dataset is imbalanced, with trash having considerably fewer images than the other categories. This imbalance is relevant when interpreting the model's classification performance.

### Dataset Splitting

The dataset was divided into training, validation, and test sets using stratified sampling to preserve the class distribution across the three subsets.

| Dataset Split | Number of Images | Percentage |
|---|---:|---:|
| Training | 1,768 | 70% |
| Validation | 379 | 15% |
| Testing | 380 | 15% |
| **Total** | **2,527** | **100%** |

A fixed random state of 42 was used to make the split reproducible.

The split assignments are stored as CSV files in `data/splits/`.

The original dataset is downloaded separately and is not included in the repository.

## 5. Exploratory Data Analysis

The initial exploration focused on understanding the dataset before model development.

The following areas were examined:

- Total number of images.
- Distribution of images across the six waste categories.
- Image dimensions and visual characteristics.
- Sample images from each category.
- Class imbalance and its potential effect on model performance.

The exploratory analysis established the dataset's class distribution and provided an understanding of the visual differences between waste categories.

## 6. Methodology

The project followed a supervised image classification workflow consisting of data preparation, baseline model development, transfer learning, fine-tuning, and model evaluation.

### 6.1 Data Preparation and Preprocessing

The images were organised into six class directories and assigned numerical labels for supervised learning.

The dataset was split into training, validation, and test subsets using stratified sampling.

Image preprocessing included:

- Resizing images to a consistent input resolution.
- Converting images into tensors.
- Normalising image channels using ImageNet mean and standard deviation for the transfer learning experiments.
- Applying random horizontal flipping and random rotation during training to introduce variation and reduce overfitting.

The validation and test transformations excluded random augmentation to ensure consistent evaluation.

### 6.2 Baseline Convolutional Neural Network

A custom convolutional neural network was developed as the baseline model.

The architecture consisted of:

- Three convolutional blocks.
- Batch normalisation.
- ReLU activation.
- Max pooling.
- Adaptive average pooling.
- Fully connected classification layers.
- Dropout regularisation.

The model was trained using the Adam optimiser and categorical cross-entropy loss.

The baseline experiment established an initial performance benchmark against which the transfer learning approach could be compared.

**Best validation accuracy: 75.46%.**

### 6.3 Transfer Learning with MobileNetV3 Small

To improve classification performance, MobileNetV3 Small pretrained on ImageNet was used.

MobileNetV3 Small is a lightweight convolutional neural network designed to provide efficient image feature extraction.

The initial transfer learning experiment involved:

1. Loading the pretrained MobileNetV3 Small architecture.
2. Freezing the feature extraction layers.
3. Replacing the original classification layer with a new layer for the six waste categories.
4. Training the new classification head while retaining the pretrained feature representations.

This approach allowed the model to reuse learned visual features rather than learning all image representations from scratch.

**Best validation accuracy: 81.53%.**

### 6.4 Model Fine-tuning

Following the initial transfer learning experiment, the model was further fine-tuned.

The last three feature blocks were unfrozen, allowing selected pretrained feature extraction layers and the classification head to adapt to the TrashNet dataset.

A lower learning rate was used during fine-tuning to reduce the risk of significantly disrupting the pretrained weights.

The fine-tuning experiment was conducted over five epochs.

The validation results were:

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 83.77% | 81.53% |
| 2 | 85.12% | 81.53% |
| 3 | 84.39% | 81.79% |
| 4 | 86.54% | 83.38% |
| 5 | 86.20% | 82.32% |

The best validation accuracy was achieved at epoch 4.

**Best validation accuracy: 83.38%.**

The best-performing fine-tuned model checkpoint was saved for subsequent evaluation and deployment.

## 7. Experimental Results and Model Evaluation

The experiments compared a custom CNN baseline, an initial MobileNetV3 Small transfer learning model, and the fine-tuned MobileNetV3 Small model.

### 7.1 Validation Performance Comparison

| Model | Best Validation Accuracy |
|---|---:|
| Baseline CNN | 75.46% |
| MobileNetV3 Small - Transfer Learning | 81.53% |
| MobileNetV3 Small - Fine-tuning | 83.38% |

The results show that transfer learning improved validation accuracy compared with the custom CNN baseline. Fine-tuning provided an additional improvement.

### 7.2 Test Set Evaluation

The fine-tuned MobileNetV3 Small model was evaluated on the held-out test set containing 380 images.

The final test results were:

| Evaluation Metric | Result |
|---|---:|
| Test Loss | 0.5623 |
| Test Accuracy | 79.21% |
| Macro F1-score | 75.54% |
| Weighted F1-score | 78.96% |

### 7.3 Per-Class Classification Results

The classification report produced the following results:

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cardboard | 92.86% | 86.67% | 89.66% | 60 |
| Glass | 72.53% | 86.84% | 79.04% | 76 |
| Metal | 84.09% | 59.68% | 69.81% | 62 |
| Paper | 79.59% | 87.64% | 83.42% | 89 |
| Plastic | 80.56% | 79.45% | 80.00% | 73 |
| Trash | 52.63% | 50.00% | 51.28% | 20 |

### 7.4 Discussion of Results

The fine-tuned MobileNetV3 Small model achieved 79.21% accuracy on the held-out test dataset.

Cardboard recorded the strongest classification performance, with an F1-score of 89.66%. Paper also performed well, achieving an F1-score of 83.42%.

Glass and plastic achieved F1-scores of 79.04% and 80.00%, respectively.

Metal recorded a lower recall of 59.68%, indicating that the model did not identify a substantial proportion of actual metal samples correctly.

Trash had the lowest F1-score at 51.28%. Its relatively small representation in the training dataset may have contributed to this result.

The model achieved 83.38% validation accuracy compared with 79.21% test accuracy. This difference indicates a generalisation gap and suggests that performance on previously unseen images remains an area for improvement.

The evaluation demonstrates that the model can learn useful visual representations for household waste classification, although performance is not uniform across all categories.

The held-out test set was used for final evaluation rather than model selection or fine-tuning.

## 8. Model Inference

A standalone prediction pipeline was developed in `predict.py`.

The script:

1. Loads the fine-tuned MobileNetV3 Small checkpoint.
2. Accepts an image path from the command line.
3. Applies the required image preprocessing.
4. Performs inference using the trained model.
5. Applies softmax to obtain class probabilities.
6. Returns the predicted waste category and confidence score.

### Example Usage

```bash
python predict.py trashnet/data/dataset-resized/cardboard/cardboard1.jpg
```

### Example Output

```text
Predicted class: cardboard
Confidence: 99.95%
```

The confidence score represents the model's predicted probability for the selected class. It should not be interpreted as the model's overall classification accuracy or as a guarantee that the prediction is correct.

## 9. FastAPI Application

The trained model was integrated into a REST API using FastAPI.

The API accepts image uploads and returns the predicted waste category and corresponding confidence score.

### Available Endpoints

| HTTP Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns API status and supported waste categories |
| POST | `/predict` | Accepts an image and returns a classification result |

### Running the API Locally

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
uvicorn app:app --reload
```

The API will be available at:

http://127.0.0.1:8000

Interactive API documentation is available at:

http://127.0.0.1:8000/docs

The `/predict` endpoint supports JPEG and PNG image uploads.

### Example Prediction Response

```json
{
    "predicted_class": "cardboard",
    "confidence": 0.9995
}
```

## 10. Docker Deployment

The FastAPI application was containerized using Docker to provide a consistent deployment environment.

The Docker image includes:

- Python 3.11.
- CPU-only PyTorch and Torchvision.
- FastAPI.
- Uvicorn.
- Python Multipart.
- Pillow.
- The trained MobileNetV3 Small model checkpoint.

### Building the Docker Image

```bash
docker build -t waste-classifier-api .
```

### Running the Container

```bash
docker run -d \
  --name waste-classifier \
  -p 8000:8000 \
  waste-classifier-api
```

### Accessing the Application

API:

http://localhost:8000/

Interactive documentation:

http://localhost:8000/docs

The Docker deployment was tested successfully. An uploaded cardboard image returned the expected prediction:

```json
{
    "predicted_class": "cardboard",
    "confidence": 0.9995
}
```

This confirmed that the trained model could be loaded and used for inference inside the Docker container.

The containerized application was also tested from a fresh GitHub clone to verify that the Docker build and API could run independently of the original development environment.

## 11. Project Structure

```text
waste-classification-capstone/
├── data/
│   └── splits/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
├── models/
│   ├── baseline_cnn.pth
│   ├── mobilenet_v3_small.pth
│   └── mobilenet_v3_small_finetuned.pth
├── notebooks/
│   ├── 01-data-exploration.ipynb
│   ├── 02-data-preparation.ipynb
│   └── 03-model-training.ipynb
├── screenshots/
│   ├── docker_prediction.png
│   ├── exploratory-data-analysis.png
│   ├── fastapi_prediction.png
│   ├── model-training_result1.png
│   ├── model-training-result2.png
│   ├── model-training-result3.png
│   └── sample-datasets.png
├── app.py
├── predict.py
├── train.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── requirements-api.txt
└── README.md
```

The original TrashNet dataset is downloaded separately and is excluded from the project repository. The CSV files containing the dataset split assignments are included.

Generated checkpoints from standalone script runs are stored in `models/script_runs/` and excluded from Git to avoid duplicating the original model checkpoints.

## 12. Installation and Reproduction

### Step 1: Clone the Repository

```bash
git clone https://github.com/JudsonMorgan/waste-classification-capstone.git
cd waste-classification-capstone
```

### Step 2: Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the Dataset

Clone the original TrashNet repository into the project root:

```bash
git clone https://github.com/garythung/trashnet.git
```

Extract `dataset-resized.zip` into:

```text
trashnet/data/
```

The expected dataset location is:

```text
trashnet/data/dataset-resized/
```

### Step 5: Run the Notebooks

Start Jupyter:

```bash
jupyter notebook
```

Run the notebooks in order:

1. `notebooks/01-data-exploration.ipynb`
2. `notebooks/02-data-preparation.ipynb`
3. `notebooks/03-model-training.ipynb`

### Step 6: Run the Standalone Training Script

The model training workflow is also available as a standalone Python script.

Run:

```bash
python train.py
```

The script trains:

- The baseline CNN.
- MobileNetV3 Small using transfer learning.
- Fine-tuned MobileNetV3 Small.

The generated model checkpoints are saved in:

```text
models/script_runs/
```

The script requires the dataset and split CSV files described above. Pretrained MobileNetV3 Small weights may also need to be downloaded by Torchvision if they are not already cached locally.

### Step 7: Run the Prediction Script

```bash
python predict.py trashnet/data/dataset-resized/cardboard/cardboard1.jpg
```

### Step 8: Run the API

```bash
uvicorn app:app --reload
```

Alternatively, build and run the Docker image using the commands in the Docker Deployment section.

## 13. Limitations and Future Improvements

Although the model achieved reasonable classification performance, several limitations were identified.

### Limitations

- **Class imbalance:** The dataset contains fewer trash images than the other categories, which may affect the model's ability to learn representative features for that class.
- **Classification performance:** Metal and trash recorded lower recall and F1-scores than the other categories.
- **Dataset size:** The dataset contains a relatively limited number of images compared with the diversity of household waste encountered in real-world environments.
- **Visual variability:** Real-world images may contain different lighting conditions, backgrounds, camera angles, and overlapping objects.
- **Confidence interpretation:** The predicted confidence score is not a calibrated measure of prediction reliability.

### Future Improvements

Potential areas for further development include:

1. Collecting additional images for underrepresented waste categories.
2. Applying more advanced data augmentation techniques.
3. Experimenting with alternative pretrained architectures.
4. Investigating class-weighted loss functions and sampling strategies.
5. Improving model calibration and prediction reliability.
6. Evaluating performance on images collected outside the original TrashNet dataset.
7. Developing a user-friendly web interface for image uploads and predictions.
8. Exploring model monitoring and production deployment strategies.

## 14. Conclusion

This project demonstrates the application of deep learning to household waste image classification using the TrashNet dataset.

Three model development experiments were conducted: a custom CNN baseline, MobileNetV3 Small transfer learning, and MobileNetV3 Small fine-tuning.

The fine-tuned MobileNetV3 Small model achieved the best validation accuracy of 83.38% and a test accuracy of 79.21% on the held-out test dataset.

The evaluation showed stronger performance on cardboard, paper, glass, and plastic, while metal and trash remained more challenging categories.

Beyond model development, the project implemented a standalone prediction pipeline, exported the training workflow into a Python script, exposed the model through a FastAPI REST API, and successfully deployed the application using Docker.

The work provides an end-to-end demonstration of machine learning model development and deployment, while identifying practical opportunities for improving automated waste classification.

## 15. Acknowledgements

- **TrashNet:** For providing the household waste image dataset used in this project.
- **PyTorch and Torchvision:** For the deep learning framework and pretrained MobileNetV3 Small architecture.
- **FastAPI:** For providing the framework used to expose the model through a REST API.
- **Docker:** For enabling containerisation and reproducible application deployment.
