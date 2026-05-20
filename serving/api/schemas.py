from pydantic import BaseModel, Field


class TransactionFeatures(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    time_since_last_tx: float = Field(..., ge=0, description="Hours since last transaction")
    merchant_risk_score: float = Field(..., ge=0, le=1)
    distance_from_home: float = Field(..., ge=0)
    device_trust_score: float = Field(..., ge=0, le=1)


class PredictionRequest(BaseModel):
    transactions: list[TransactionFeatures]


class PredictionResult(BaseModel):
    fraud_probability: float
    is_fraud: bool
    model_version: str


class PredictionResponse(BaseModel):
    predictions: list[PredictionResult]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_loaded: bool
