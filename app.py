from fastapi import FastAPI
from pydantic import BaseModel

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# Load Model & Tokenizer
model_path = "distilbert_model"
tokenizer_path = "distilbert_tokenizer"

tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

model = AutoModelForSequenceClassification.from_pretrained(model_path)

model.eval()


# FastAPI App
app = FastAPI(
    title="DistilBERT Toxic Classification API"
)


# Labels Mapping
label_map = {
    0: "Safe",
    1: "Violent Crimes",
    2: "Elections",
    3: "Sex-Related Crimes",
    4: "unsafe",
    5: "Non-Violent Crimes",
    6: "Child Sexual Exploitation",
    7: "Unknown S-Type",
    8: "Suicide & Self-Harm"
}

# Request Schema
class TextInput(BaseModel):
    text: str


# Home Endpoint
@app.get("/")
def home():
    return {
        "message": "API is running successfully"
    }


# Prediction Endpoint
@app.post("/predict")
def predict(data: TextInput):

    # User input
    text = data.text

    # Tokenization
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    # Prediction
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits

    # Convert logits -> probabilities
    probs = torch.softmax(logits, dim=1)

    # Predicted class
    predicted_class_id = torch.argmax(probs, dim=1).item()

    # Confidence
    confidence = probs[0][predicted_class_id].item()

    # Dynamic number of classes
    num_classes = probs.shape[1]

    # All probabilities
    all_probs = {
        str(i): float(probs[0][i])
        for i in range(num_classes)
}

    # Final Response
    return {
        "prediction": label_map[predicted_class_id],
        "confidence": round(confidence, 4),
        "probabilities": all_probs
    }