"""
schemas.py  — REPA Component 5
Pydantic request/response models for the Real-Time Engagement Prediction Agent API.

Domain overview
---------------
PostIn         → raw social-media post submitted for scoring
PostOut        → PostIn enriched with DB id
EngagementPrediction → ML output (3 heads + engagement_rate + curve + confidence band)
SHAPExplanation      → top-6 feature contributions (waterfall for Panel 5)
CounterfactualRequest/Response → "what-if" panel (Panel 6)
AgentStatus    → live state of 4 REPA agents + Bayesian α/β/γ weights
AlertOut       → VIRAL_ALERT / CASCADE / CLASH / BOOST / STYLE_MISMATCH
ReplayConfig/State   → Dataset 2 chronological replay control
WSMessage      → WebSocket envelope pushed to /live/stream every ~10 s
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CurveShape(str, Enum):
    SPIKE_AND_DIE   = "SPIKE_AND_DIE"    # fast peak, rapid decay   → −15% adj
    SLOW_BURN       = "SLOW_BURN"         # accumulates past 48h     → +10% adj
    STEADY          = "STEADY"            # flat, consistent         →  +0%
    VIRAL_BREAKOUT  = "VIRAL_BREAKOUT"    # exponential growth       → +35% adj
    UNKNOWN         = "UNKNOWN"           # not enough data yet


class AlertType(str, Enum):
    VIRAL_ALERT     = "VIRAL_ALERT"       # velocity > 3× brand baseline
    CASCADE         = "CASCADE"           # repost chain detected
    CLASH           = "CLASH"             # competitor posted same hashtag
    BOOST           = "BOOST"             # influencer collab amplification
    STYLE_MISMATCH  = "STYLE_MISMATCH"    # impressions high, likes low


class AgentName(str, Enum):
    PRE_PUBLISH = "pre_publish"           # Agent 1 — pre-flight scorer
    VELOCITY    = "velocity"              # Agent 2 — T+2..30 min velocity
    PLATFORM    = "platform"             # Agent 3 — competitor / context
    STYLE       = "style"                # Agent 4 — live comment classifier


class WSSChannel(str, Enum):
    ALL        = "all"
    PREDICTION = "prediction"
    ALERT      = "alert"
    AGENT      = "agent"
    REPLAY     = "replay"
    SYSTEM     = "system"


class ReplayStatus(str, Enum):
    IDLE     = "idle"
    RUNNING  = "running"
    PAUSED   = "paused"
    FINISHED = "finished"


# ---------------------------------------------------------------------------
# Post (input to prediction pipeline)
# ---------------------------------------------------------------------------


class PostIn(BaseModel):
    """
    Raw post submitted for engagement prediction.
    Field names match Component 2 feature-engineering inputs.
    """
    text_content:    str   = Field(..., min_length=1, max_length=2000)
    brand_name:      str   = Field(..., min_length=1, max_length=64)
    mentions:        List[str] = Field(default_factory=list)
    hashtags:        List[str] = Field(default_factory=list)
    has_image:       bool  = False
    followers_count: int   = Field(default=10_000, ge=0)
    timestamp:       datetime = Field(default_factory=datetime.utcnow)

    # Optional pre-computed scores from Component 2 (speeds up inference)
    hook_score:             Optional[float] = Field(None, ge=0.0, le=1.0)
    style_composite_score:  Optional[float] = Field(None, ge=-1.0, le=1.0)
    collab_score:           Optional[float] = Field(None, ge=0.0, le=1.0)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


class PostOut(PostIn):
    id:          int
    received_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Engagement Prediction (Component 3 output)
# ---------------------------------------------------------------------------


class EngagementPrediction(BaseModel):
    """
    Full ML prediction payload.
    *_log values are in log1p space (matching Component 3 training targets).
    To recover actual counts: value ≈ exp(x) − 1
    """
    post_id:    Optional[int] = None
    brand_name: str

    # Three independent LightGBM regression heads
    likes_log:    float
    reposts_log:  float
    comments_log: float

    # Primary fused metric (Component 3 primary head)
    engagement_rate_log: float

    # 3-point engagement curve
    engagement_1h:   float = Field(description="T+1h prediction (log1p)")
    engagement_6h:   float = Field(description="T+6h prediction (log1p)")
    engagement_48h:  float = Field(description="T+48h prediction (log1p)")

    # Curve shape classifier
    curve_shape:           CurveShape = CurveShape.UNKNOWN
    curve_adjustment_pct:  float = 0.0   # applied trajectory correction

    # Bayesian confidence band (narrows as live data arrives)
    confidence:      float = Field(default=0.5, ge=0.0, le=1.0)
    confidence_low:  float
    confidence_high: float

    predicted_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


# ---------------------------------------------------------------------------
# SHAP Explainability (Panel 5)
# ---------------------------------------------------------------------------


class SHAPFeature(BaseModel):
    rank:             int   = Field(ge=1, le=6)
    feature_name:     str
    contribution:     float          # signed SHAP value
    contribution_pct: float          # |contrib| / Σ|contribs| × 100
    direction:        str            # "positive" | "negative"
    current_value:    Optional[float] = None
    readable_label:   Optional[str]  = None   # human label for dashboard


class SHAPExplanation(BaseModel):
    """Top-6 SHAP features for one prediction (Panel 5 payload)."""
    post_id:             Optional[int] = None
    brand_name:          str
    predicted_at:        datetime
    engagement_rate_log: float
    top_features:        List[SHAPFeature] = Field(min_length=1, max_length=6)
    base_value:          float   # average model output (SHAP background)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


# ---------------------------------------------------------------------------
# Counterfactual — "What if?" (Panel 6)
# ---------------------------------------------------------------------------


class CounterfactualModification(BaseModel):
    field_name:     str   # must be a valid PostIn field
    original_value: Any
    modified_value: Any
    readable_label: Optional[str] = None


class CounterfactualRequest(BaseModel):
    base_post:     PostIn
    modifications: List[CounterfactualModification] = Field(min_length=1, max_length=5)


class CounterfactualSuggestion(BaseModel):
    suggestion_text:    str
    field_to_change:    str
    predicted_lift_pct: float   # e.g. +34.2 = 34.2% increase in engagement_rate
    new_value:          Any


class CounterfactualResponse(BaseModel):
    base_engagement_rate_log:     float
    modified_engagement_rate_log: float
    delta:       float       # modified − base
    delta_pct:   float       # % change
    modified_curve_shape: CurveShape
    modified_confidence:  float
    suggestions: List[CounterfactualSuggestion] = Field(default_factory=list, max_length=3)
    shap_before: Optional[List[SHAPFeature]] = None
    shap_after:  Optional[List[SHAPFeature]] = None


# ---------------------------------------------------------------------------
# Agent system (Component 4 bridge)
# ---------------------------------------------------------------------------


class AgentInfo(BaseModel):
    name:        AgentName
    running:     bool
    last_update: Optional[datetime] = None
    last_signal: Optional[str] = None
    weight:      float = Field(ge=0.0, le=1.0)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


class AgentStatus(BaseModel):
    """
    Aggregated state of all 4 REPA agents + Bayesian blending weights.

    Blending formula:
        final_pred(t) = α × pre_publish
                      + β(t) × early_velocity
                      + γ(t) × live_signals
        where β and γ grow over time; at T=6h live signals carry 90% weight.
    """
    agents:                  List[AgentInfo]
    alpha:                   float    # pre-publish weight
    beta:                    float    # early velocity weight
    gamma:                   float    # live signals weight
    time_since_post_minutes: float = 0.0
    active_alerts:           List[str] = Field(default_factory=list)
    last_blend_at:           Optional[datetime] = None

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


class AlertOut(BaseModel):
    id:           int
    alert_type:   AlertType
    brand_name:   str
    post_id:      Optional[int] = None
    message:      str
    severity:     str = "warning"    # "info" | "warning" | "critical"
    triggered_at: datetime
    metadata:     Dict[str, Any] = Field(default_factory=dict)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


# ---------------------------------------------------------------------------
# WebSocket envelope
# ---------------------------------------------------------------------------


class WSMessage(BaseModel):
    """
    Envelope for every message pushed over /live/stream.

    type values
    -----------
    "prediction"         EngagementPrediction payload
    "shap"               SHAPExplanation payload
    "alert"              AlertOut payload
    "agent_update"       AgentStatus payload
    "replay_tick"        ReplayTick payload
    "confidence_update"  {post_id, confidence, low, high, band_width}
    "system"             {message: str}
    "error"              {detail: str}
    """
    type:    str
    channel: WSSChannel = WSSChannel.ALL
    payload: Any
    ts:      datetime = Field(default_factory=datetime.utcnow)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


class WSSubscribeMessage(BaseModel):
    action:       str                           # "subscribe" | "unsubscribe"
    channel:      WSSChannel = WSSChannel.ALL
    brand_filter: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Replay (Dataset 2 chronological playback)
# ---------------------------------------------------------------------------


class ReplayConfig(BaseModel):
    dataset:              str   = Field(default="dataset2")
    speed:                float = Field(default=1.0, ge=0.1, le=200.0)
    loop:                 bool  = False
    brand_filter:         List[str] = Field(
        default_factory=list,
        description="Only replay posts from these brands. Empty = all 16 brands."
    )
    start_offset_seconds: float = Field(default=0.0, ge=0.0)


class ReplayTick(BaseModel):
    """One post+prediction bundle emitted during Dataset 2 replay."""
    tick_index:    int
    total_ticks:   int
    post:          PostOut
    prediction:    EngagementPrediction
    shap:          Optional[SHAPExplanation] = None
    alerts_fired:  List[AlertOut] = Field(default_factory=list)

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


class ReplayState(BaseModel):
    status:          ReplayStatus
    dataset:         str
    speed:           float
    loop:            bool
    brand_filter:    List[str] = Field(default_factory=list)
    ticks_sent:      int   = 0
    ticks_total:     int   = 0
    elapsed_seconds: float = 0.0
    progress_pct:    float = 0.0
    current_brand:   Optional[str] = None


# ---------------------------------------------------------------------------
# Component 3 model metrics (loaded from metrics.json)
# ---------------------------------------------------------------------------


class TargetMetrics(BaseModel):
    target: str
    rmse:   float
    mae:    float
    mape:   Optional[float] = None
    r2:     float


class ModelMetrics(BaseModel):
    val_engagement_rate_rmse: float
    val_likes_rmse:           float
    val_reposts_rmse:         Optional[float] = None
    val_comments_rmse:        Optional[float] = None
    curve_shape_accuracy:     float
    per_target:               List[TargetMetrics] = Field(default_factory=list)
    per_brand:                Dict[str, float]    = Field(default_factory=dict)
    inference_time_ms:        float = 0.0
    trained_at:               Optional[datetime]  = None

    model_config = {"json_encoders": {datetime: lambda v: v.isoformat()}}


class FeatureImportanceItem(BaseModel):
    rank:           int
    feature:        str
    importance:     float
    importance_pct: float


# ---------------------------------------------------------------------------
# Generic API wrappers
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status:        str
    version:       str
    redis_ok:      bool
    db_ok:         bool
    model_loaded:  bool
    uptime_seconds: float


class PaginatedResponse(BaseModel):
    items:     List[Any]
    total:     int
    page:      int
    page_size: int
    pages:     int


class BatchPredictResponse(BaseModel):
    predictions:      List[EngagementPrediction]
    shap_explanations: List[SHAPExplanation]
    accepted:         int
    rejected:         int
    processing_time_ms: float
