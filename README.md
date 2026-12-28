<div align="center">

# ReviewSense AI
### Neural Customer Review Rating Analyzer

**An end-to-end deep learning application that predicts 1–5 star ratings from customer reviews using a SimpleRNN model.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-SimpleRNN-7C3AED)](#model-architecture)
[![Status](https://img.shields.io/badge/Status-Completed-16A34A)](#)

</div>

---

## Application Preview
Live deployed: https://sentiment-review-analyzer-dwyjtpkadpdcjkwdn2nwg8.streamlit.app/

### Prediction Results

The analyzer displays the predicted star rating, sentiment category, model confidence, and probability distribution across all five rating classes.

<p align="center">
  <img width="1741" height="972" alt="Screenshot 2026-12-28 061058" src="https://github.com/user-attachments/assets/8df7d90e-2c39-4cf7-8db3-5eb0fb569e01" />

</p>

### Model Performance Dashboard

The performance dashboard presents the evaluation metrics and confusion matrix for the trained SimpleRNN model.

<p align="center">
  <img width="1773" height="970" alt="Screenshot 2026-12-28 060834" src="https://github.com/user-attachments/assets/440bb6af-5183-49c1-bd38-c38dabecd251" />

</p>
<img width="1280" height="937" alt="Screenshot 2026-12-28 060907" src="https://github.com/user-attachments/assets/a92d59af-d7dc-4a4d-a1da-d2d9fac1b69b" />


---

## Overview

**ReviewSense AI** is a neural-network-based customer review rating analyzer. It processes natural-language product reviews and predicts the corresponding star rating from **1 to 5**.

Instead of treating review analysis only as positive/negative sentiment classification, this project approaches it as a **five-class rating prediction problem**. The Streamlit application provides an interactive interface for individual predictions, batch analysis, prediction history, model evaluation, dataset exploration, and word-level explanation through perturbation-based occlusion.

## Key Features

- **Single Review Analysis** — enter a customer review and receive a predicted 1–5 star rating.
- **Rating Probability Distribution** — inspect the model's probability for each of the five rating classes.
- **Prediction Confidence** — view the predicted class probability as a confidence score.
- **Batch Review Analysis** — upload a CSV, select the review-text column, and analyze multiple reviews.
- **Prediction History** — review predictions generated during the current app session.
- **Model Performance Dashboard** — inspect accuracy, precision, recall, F1 score, MAE, exact accuracy, within-one-star accuracy, and the confusion matrix.
- **Dataset Explorer** — explore rating distribution, review-length patterns, and dataset summary information.
- **Explainable AI** — use perturbation-based word occlusion to estimate how removing individual words changes the model's predicted rating.
- **Exportable Results** — download batch predictions and supported analysis outputs as CSV files.

## Model Performance

The following values are from the evaluation dashboard shown above.

| Metric | Result |
|---|---:|
| Accuracy | **60.74%** |
| Precision | **49.15%** |
| Recall | **60.74%** |
| F1 Score | **51.51%** |
| Mean Absolute Error (MAE) | **0.8110** |
| Exact Accuracy | **60.74%** |
| Within One Star Accuracy | **77.38%** |

### Reading these results

- **Accuracy (60.74%)**: the proportion of test examples for which the predicted star rating exactly matches the actual rating.
- **MAE (0.8110)**: the average absolute difference between predicted and actual star ratings. A lower value is better.
- **Within One Star (77.38%)**: the proportion of predictions that are no more than one star away from the actual rating.
- **Precision and F1** are lower than accuracy, indicating that performance is not equally strong across all rating classes.

The confusion matrix also shows that the model predicts the **5-star class much more frequently** than some middle classes. In particular, the displayed matrix contains no correct 2-star predictions and relatively few correct 4-star predictions. This is an important limitation: overall accuracy alone does not describe class-wise performance. The model can be improved through class balancing, more representative training data, hyperparameter tuning, and stronger sequence architectures.

> **Note:** The 95.55% confidence in the prediction screenshot belongs to that individual example. It is not the model's overall test accuracy.

## Dataset

- **Source:** [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- **Category:** All_Beauty
- **Training subset:** first 20,000 records used for this project
- **Task:** five-class star-rating prediction
- **Target labels:** 1, 2, 3, 4, and 5 stars
- **Split:** stratified training, validation, and test partitions (80% / 10% / 10%)

The project uses the review text as input and the numerical star rating as the target. The dataset is a subset used for this experiment; results should not be interpreted as performance on the entire Amazon Reviews 2023 collection.

## Text Preprocessing

The text preprocessing pipeline applies the following steps:

1. Convert text to lowercase.
2. Remove URLs.
3. Remove HTML tags.
4. Remove punctuation while retaining apostrophes.
5. Normalize repeated whitespace.
6. Tokenize text using the fitted Keras tokenizer.
7. Convert tokens into integer sequences.
8. Pad or truncate sequences to a fixed length of 150 tokens.

The tokenizer is configured with a vocabulary limit of **20,000 words** and an out-of-vocabulary token (`<OOV>`).

## Model Architecture

The model uses a trainable embedding layer followed by a Simple Recurrent Neural Network.

```text
Input Review
     │
     ▼
Text Preprocessing
     │
     ▼
Tokenizer
(20,000-word vocabulary)
     │
     ▼
Sequence Padding
(Max Length = 150)
     │
     ▼
Embedding Layer
(20,000 × 64, mask_zero=True)
     │
     ▼
SimpleRNN
(64 units, tanh)
     │
     ▼
Dropout
(0.30)
     │
     ▼
Dense
(32 units, ReLU)
     │
     ▼
Output Layer
(5 units, Softmax)
     │
     ▼
Predicted Rating
(1–5 Stars)
```

### Architecture Configuration

| Component | Configuration |
|---|---|
| Embedding | 20,000 vocabulary size, 64 dimensions |
| Recurrent layer | SimpleRNN, 64 units, `tanh` |
| Regularization | Dropout, 0.30 |
| Dense hidden layer | 32 units, `ReLU` |
| Output layer | 5 units, `Softmax` |
| Maximum sequence length | 150 |
| Approx. trainable parameters | 1,290,501 |
| Training callbacks | Early stopping and model checkpointing |

The final Softmax layer produces a probability distribution over the five rating classes. The class with the highest probability is mapped back to its corresponding star rating.

## Explainable AI

ReviewSense AI includes a perturbation-based word-occlusion explanation workflow:

1. The complete review is passed through the model to obtain its original prediction.
2. Individual words are removed or occluded one at a time.
3. The modified review is passed through the model again.
4. The change in the predicted-class probability is used as an estimate of that word's influence.
5. Words are presented as supporting or opposing influences in the explanation view.

This is a model-behaviour inspection technique, not a guarantee of causal explanation. Word importance can depend on context and interactions between words.

## Project Structure

```text
Sentiment-Review-Analyzer/
│
├── artifacts/
│   ├── class_mapping.json
│   ├── config.json
│   ├── dataset_summary.json
│   ├── evaluation_results.json
│   └── tokenizer.pkl
│
├── models/
│   └── reviewsense_model.keras
│
├── app.py
├── requirements.txt
└── README.md
```

For the screenshots in this README, add the two image files to an `assets/` folder:

```text
assets/
├── prediction-results.webp
└── model-performance-dashboard.webp
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Pranav123221/sentiment-review-analyzer.git
cd sentiment-review-analyzer
```

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify the project files

Make sure the trained model and required artifacts are present:

- `models/reviewsense_model.keras`
- `artifacts/tokenizer.pkl`
- `artifacts/config.json`
- `artifacts/class_mapping.json`
- `artifacts/evaluation_results.json`
- `artifacts/dataset_summary.json`

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser to use the application.

## Example Input

```text
This product is absolutely amazing. Excellent quality, fast delivery
and great value for money. I really love it.
```

The application returns:

- Predicted star rating
- Sentiment category
- Prediction confidence
- Probability distribution across 1–5 stars

The actual output depends on the trained model and the input review.

## Technology Stack

| Area | Tools |
|---|---|
| Programming language | Python |
| Deep learning | TensorFlow, Keras |
| Neural architecture | Embedding, SimpleRNN, Dense |
| Text processing | Keras Tokenizer, sequence padding |
| Data processing | NumPy, Pandas |
| Model evaluation | Scikit-learn |
| Visualization | Plotly, Matplotlib, Seaborn |
| Web application | Streamlit |
| Model format | Keras `.keras` |
| Serialization | Pickle, JSON |

## Current Limitations

- The model was trained on a 20,000-record subset from one product category, not the full dataset.
- Rating classes are not predicted equally well; middle-star classes are a particular weakness in the displayed confusion matrix.
- A SimpleRNN may have difficulty retaining long-range context compared with more advanced sequence models.
- Prediction confidence is the model's output probability, not a calibrated guarantee of correctness.
- Word-occlusion explanations are approximate and can be affected by word interactions.

## Potential Improvements

- Train and evaluate on a larger, more balanced and diverse review dataset.
- Apply class weighting or resampling and compare class-wise metrics.
- Tune sequence length, vocabulary size, embedding dimensions, and recurrent units.
- Compare SimpleRNN with LSTM, GRU, and Transformer-based models.
- Add probability calibration and deeper error analysis.
- Evaluate generalization on product categories not used during training.
- Add automated tests for preprocessing, inference, and CSV batch handling.

## Author

**Pranav Sharma**

- GitHub: [@Pranav123221](https://github.com/Pranav123221)

---

<div align="center">

**ReviewSense AI — Turning customer feedback into structured rating insights.**

</div>
