from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Response
from pydantic import BaseModel, ConfigDict, Field

MODEL_NAME = "titanic-survival"


class Passenger(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    pclass: Literal[1, 2, 3]
    sex: Literal["male", "female"]
    age: Annotated[float, Field(ge=0)] | None = None
    sibsp: Annotated[int, Field(ge=0)]
    parch: Annotated[int, Field(ge=0)]
    fare: Annotated[float, Field(ge=0)] | None = None


class Prediction(BaseModel):
    survival_probability: float
    survived: int


@asynccontextmanager
async def lifespan(app):
    local_path = os.environ.get("LOCAL_MODEL_PATH")
    if local_path:
        app.state.model = joblib.load(Path(local_path))
        app.state.version = "local"
    else:
        import mlflow

        client = mlflow.MlflowClient()
        version = client.get_model_version_by_alias(MODEL_NAME, "champion").version
        app.state.model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
        if client.get_model_version_by_alias(MODEL_NAME, "champion").version != version:
            raise RuntimeError("The champion alias changed during startup. Restart the pod.")
        app.state.version = str(version)
    yield


app = FastAPI(title="Titanic Inference API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.version}


@app.post("/infer", response_model=Prediction)
def infer(passenger: Passenger, response: Response):
    values = passenger.model_dump()
    frame = pd.DataFrame([{
        "Pclass": values["pclass"],
        "Sex": values["sex"],
        "Age": values["age"],
        "SibSp": values["sibsp"],
        "Parch": values["parch"],
        "Fare": values["fare"],
    }]).astype({column: "float64" for column in ["Pclass", "Age", "SibSp", "Parch", "Fare"]})
    probability = float(app.state.model.predict_proba(frame)[0, 1])
    response.headers["X-Model-Version"] = app.state.version
    return Prediction(survival_probability=probability, survived=int(probability >= 0.5))
