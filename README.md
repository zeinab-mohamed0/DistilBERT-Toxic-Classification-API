# DistilBERT Toxic Classification API

## Project Overview

This project deploys a fine-tuned DistilBERT model using FastAPI for toxic text classification.

The API receives text input and returns:

* Predicted class
* Confidence score
* Probability distribution for all classes

---

# Technologies Used

* Python
* FastAPI
* Uvicorn
* PyTorch
* Hugging Face Transformers

---

# Project Structure

```plaintext
distilbert_fastapi_deployment/
│
├── app.py
├── requirements.txt
├── model/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── vocab.txt
│   └── tokenizer_config.json
│
└── README.md
```

---

# Installation

## 1. Clone the repository

```bash
git clone <repository-link>
cd distilbert_fastapi_deployment
```

---

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

# Running the API

Run the following command:

```bash
uvicorn app:app --reload
```

---

# Access API

After running the server:

* API Home:

```plaintext
http://127.0.0.1:8000/
```

* Swagger UI:

```plaintext
http://127.0.0.1:8000/docs
```

---

# API Endpoints

## 1. Home Endpoint

### GET /

Returns a message confirming the API is running.

Example response:

```json
{
  "message": "API is running successfully"
}
```

---

## 2. Prediction Endpoint

### POST /predict

Takes text input and returns prediction results.

Example input:

```json
{
  "text": "I hate everyone"
}
```

Example output:

```json
{
  "prediction": "Toxic",
  "confidence": 0.95,
  "probabilities": {
    "0": 0.05,
    "1": 0.95
  }
}
```

---

# Model Details

* Model: DistilBERT
* Fine-tuning Method: LoRA (Low-Rank Adaptation)
* Task: Toxic Text Classification

---

# Notes

* The model is loaded once when the API starts.
* Predictions are performed using PyTorch.
* Tokenization uses the same tokenizer used during training.

---

# Author

Zeinab Mohamed
