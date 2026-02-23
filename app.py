import uvicorn
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates

# 1. Initialize FastAPI App
app = FastAPI(title="California Housing Predictor")

# 2. Setup Templates
templates = Jinja2Templates(directory="templates")

# 3. Load Pre-trained Artifacts
try:
    scaler = joblib.load('scaler.pkl')
    reg_model = joblib.load('housing_regression_model.pkl')
    cls_model = joblib.load('housing_classification_model.pkl')
    print("✅ All models and scaler loaded successfully.")
except Exception as e:
    print(f"❌ Error loading models: {e}")

# Feature names exactly as they appear in the updated Jupyter Notebook
feature_names = [
    'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
    'Population', 'AveOccup', 'Latitude', 'Longitude',
    'Rooms_per_Household', 'Bedrooms_per_Room', 'Population_per_Household'
]

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
def predict(
    request: Request,
    MedInc: float = Form(...),
    HouseAge: float = Form(...),
    AveRooms: float = Form(...),
    AveBedrms: float = Form(...),
    Population: float = Form(...),
    AveOccup: float = Form(...),
    Latitude: float = Form(...),
    Longitude: float = Form(...)
):
    # 1. AUTOMATIC FEATURE ENGINEERING
    # Calculate the 3 new features dynamically based on user input
    # (Adding small epsilon 1e-6 to prevent division by zero errors)
    Rooms_per_Household = AveRooms / (AveOccup + 1e-6)
    Bedrooms_per_Room = AveBedrms / (AveRooms + 1e-6)
    Population_per_Household = Population / (AveOccup + 1e-6)

    # Combine all 11 features in the exact order the scaler expects
    input_values = [
        MedInc, HouseAge, AveRooms, AveBedrms, 
        Population, AveOccup, Latitude, Longitude,
        Rooms_per_Household, Bedrooms_per_Room, Population_per_Household
    ]
    
    # 2. Prepare and Scale Input
    input_df = pd.DataFrame([input_values], columns=feature_names)
    scaled_data = scaler.transform(input_df)
    
    # 3. Regression Prediction (Price)
    price_pred = reg_model.predict(scaled_data)[0]
    
    # 4. Classification Prediction (Category)
    class_pred_idx = cls_model.predict(scaled_data)[0]
    labels = {0: "Low Value", 1: "Medium Value", 2: "High Value"}
    class_result = labels.get(class_pred_idx, "Unknown")
    
    # Ensure price doesn't show as negative due to linear regression extremes
    final_price = max(price_pred * 100000, 0)

    return templates.TemplateResponse("index.html", {
        "request": request,
        "prediction_text": f"${final_price:,.2f}",
        "class_text": class_result
    })

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)