from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pickle
import uvicorn
import os

app = FastAPI(title="Email Spam Detection API")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load models safely
try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    print("Models loaded successfully!")
except Exception as e:
    print(f"Error loading models: {e}")
    model = None
    vectorizer = None

class EmailRequest(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)

@app.post("/predict")
async def predict_spam(email: EmailRequest):
    if not model or not vectorizer:
        return {"error": "Models are not loaded correctly. Please check server logs."}
    
    try:
        # Transform the text using the loaded vectorizer
        transformed_text = vectorizer.transform([email.text])
        
        # Predict using the loaded model
        prediction = model.predict(transformed_text)[0]
        
        # Determine label
        # Trying to handle numeric or string predictions
        is_spam = False
        if str(prediction) == '1' or str(prediction).lower() == 'spam':
            is_spam = True
            
        label = "Spam Detected" if is_spam else "Safe Email"
        
        # Confidence logic
        confidence = "N/A"
        try:
             # Try to get probability for the predicted class
             prob = model.predict_proba(transformed_text)[0]
             confidence = f"{round(max(prob) * 100, 2)}%"
        except AttributeError:
             pass # Model might not support predict_proba
        except Exception:
             pass
        
        return {
            "is_spam": is_spam,
            "label": label,
            "prediction_raw": str(prediction),
            "confidence": confidence
        }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
