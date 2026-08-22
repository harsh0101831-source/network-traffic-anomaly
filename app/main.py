from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from app.schemas import NetworkTrafficInput
from app.model import predict
from app.database import init_db, log_prediction
from app.chart import generate_history_chart

app = FastAPI(title="Network Traffic Anomaly Detection")
templates = Jinja2Templates(directory="app/templates")

@app.on_event("startup")
def startup():
    init_db()

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {})

@app.post("/predict")
def predict_traffic(data: NetworkTrafficInput):
    try:
        label, confidence = predict(data.dict())
        log_prediction(label, confidence)
        return {"prediction": label, "confidence": round(confidence, 4)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/history-chart")
def history_chart():
    buf = generate_history_chart()
    return StreamingResponse(buf, media_type="image/png")