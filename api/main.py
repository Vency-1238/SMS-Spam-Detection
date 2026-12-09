import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("sms_spam_api")
logging.basicConfig(level=logging.INFO)


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "artifacts" / "model.joblib"
WEBSITE_DIR = BASE_DIR / "website"
INDEX_FILE = WEBSITE_DIR / "index.html"


class PredictRequest(BaseModel):
    """JSON body sent by the website or API client."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="SMS text to classify (1-1000 characters).",
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        """Trim the message and reject whitespace-only input."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message must not be empty or whitespace only.")
        return cleaned


class PredictResponse(BaseModel):
    """Prediction returned to the client."""

    message: str
    prediction: Literal["SPAM", "HAM"]
    spam_probability: float = Field(..., ge=0.0, le=1.0)
    ham_probability: float = Field(..., ge=0.0, le=1.0)


class HealthResponse(BaseModel):
    """Simple health and readiness information."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    model_file: str = "artifacts/model.joblib"


def load_pipeline():
    """Load the saved pipeline. Return None if it is missing or invalid."""
    if not MODEL_FILE.exists():
        logger.warning(
            "Model file not found at %s. Run: python code/train.py", MODEL_FILE
        )
        return None

    try:
        model = joblib.load(MODEL_FILE)
    except Exception:
        logger.exception("The model file exists but could not be loaded.")
        return None

    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        logger.error("The saved object is not a usable classification pipeline.")
        return None

    return model


def get_model():
    """Return the loaded model, trying again if it was not ready at startup."""
    model = getattr(app.state, "model", None)
    if model is None:
        model = load_pipeline()
        if model is not None:
            app.state.model = model
    return model


def model_display_name(model) -> str:
    """Return a friendly model name for the health endpoint."""
    try:
        classifier = model.named_steps["classifier"]
        return classifier.__class__.__name__
    except (AttributeError, KeyError):
        return model.__class__.__name__


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model when the server starts."""
    app.state.model = load_pipeline()
    if app.state.model is None:
        logger.warning(
            "API started without a model. Prediction requests will return 503 "
            "until the model is trained and the server is restarted."
        )
    else:
        logger.info("Model loaded successfully from %s", MODEL_FILE)
    yield
    app.state.model = None


app = FastAPI(
    title="SMS Spam Detection API",
    description=(
        "Classifies SMS messages as spam or ham using a trained TF-IDF + "
        "machine learning pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
def health():
    """Check that the API is running and whether the model is loaded."""
    model = get_model()
    if model is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=model_display_name(model),
    )


@app.post("/api/predict", response_model=PredictResponse, tags=["prediction"])
def predict(payload: PredictRequest):
    """Classify an SMS message using the actual trained ML pipeline."""
    model = get_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Prediction model is not available. "
                "Train it with: python code/train.py, then restart the API."
            ),
        )

    try:
        predicted_class = int(model.predict([payload.message])[0])
        probabilities = model.predict_proba([payload.message])[0]

        classes = [int(label) for label in model.classes_]
        spam_probability = float(probabilities[classes.index(1)])
        ham_probability = float(probabilities[classes.index(0)])
    except Exception:
        logger.exception("Prediction failed for message: %r", payload.message)
        raise HTTPException(
            status_code=500,
            detail="Prediction failed because of an internal server error.",
        )

    prediction: Literal["SPAM", "HAM"] = "SPAM" if predicted_class == 1 else "HAM"

    return PredictResponse(
        message=payload.message,
        prediction=prediction,
        spam_probability=round(spam_probability, 6),
        ham_probability=round(ham_probability, 6),
    )


if WEBSITE_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEBSITE_DIR), name="static")


@app.get("/", include_in_schema=False)
def home():
    """Serve the SMS Spam Detector website."""
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="Website file not found.")
    return FileResponse(INDEX_FILE)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
