import joblib
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Spam/Ticket Classifier", version = "1.0.0")
app.mount("/static", StaticFiles(directory="web"), name="static")

model = None

class PredictRequest(BaseModel):
    text: str
    
class PredictResponse(BaseModel):
    label: str
    confidence: float
    
@app.on_event("startup")
def load_model():
    global model
    model = joblib.load("models/model.joblib")
    
    
@app.get("/", response_class=HTMLResponse)
def home():
    with open("web/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/api/v1/health")
def health():
    return {"status" : "ok", "model_loaded": model is not None}

@app.post("/predict",response_model=PredictResponse)
def predict(req: PredictRequest):
    
    if model is None:
        return PredictResponse(label="error", confidence=0.0)
    
    label = model.predict([req.text])[0]

    proba = model.predict_proba([req.text])[0]  
    classes = list(model.classes_)              
    idx = classes.index(label)                  
    confidence = float(proba[idx])

    return PredictResponse(label=label, confidence=round(confidence, 4))