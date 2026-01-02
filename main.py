from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pickle
import pandas as pd
import os

app = FastAPI()

# ---------- PATH FIX (IMPORTANT) ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATIC_DIR = os.path.join(BASE_DIR, "../frontend/static")
TEMPLATE_DIR = os.path.join(BASE_DIR, "../frontend/templates")
MODEL_PATH = os.path.join(BASE_DIR, "house_model.pkl")

# ---------- LOAD MODEL ----------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ---------- STATIC & TEMPLATES ----------
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATE_DIR)

# ---------- HOME ROUTE ----------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# ---------- PREDICT ROUTE ----------
@app.post("/predict")
async def predict(request: Request):
    data = await request.json()

    columns = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude"
    ]

    df = pd.DataFrame([[ 
        data["MedInc"],
        data["HouseAge"],
        data["AveRooms"],
        data["AveBedrms"],
        data["Population"],
        data["AveOccup"],
        data["Latitude"],
        data["Longitude"]
    ]], columns=columns)

    prediction = model.predict(df)[0]
    price = round(prediction * 100000, 2)

    return {"predicted_price": price}
