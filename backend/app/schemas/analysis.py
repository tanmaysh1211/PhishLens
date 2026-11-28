from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict
from datetime import datetime

class RuleResult(BaseModel):
    rule_name: str
    severity: str
    confidence: float = Field(ge=0, le=1)
    reason: str

class URLFindingBase(BaseModel):
    url: str
    flags: List[str] = Field(default_factory=list)
    entropy: float = 0.0
    is_suspicious: bool = False

    @field_validator("flags", mode="before")
    @classmethod
    def parse_flags(cls, value):
        if isinstance(value, str):
            return [x.strip() for x in value.split(",") if x.strip()]
        return value or []

class LLMReportBase(BaseModel):
    threat_type: str
    severity: str
    summary: str
    indicators: List[str] = Field(default_factory=list)
    recommendations: str
    executive_summary: str

class AnalysisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50000)
    raw_eml: Optional[str] = Field(default=None, max_length=100000)

class AnalysisResponse(BaseModel):
    id: int
    text: str
    raw_eml: Optional[str] = None
    prediction_label: str
    risk_score: float = Field(ge=0, le=100)
    model_version: str
    processing_time: float
    created_at: datetime
    rules_triggered: List[RuleResult] = Field(default_factory=list)
    url_findings: List[URLFindingBase] = Field(default_factory=list)
    token_attributions: List[Dict] = Field(default_factory=list)
    llm_report: Optional[LLMReportBase] = None

class DashboardStats(BaseModel):
    total_analyses: int
    avg_risk_score: float
    risk_distribution: Dict[str, int]
    threat_categories: Dict[str, int]
    processing_latency: float
    top_suspicious_domains: List[Dict[str, int]]
    recent_analyses: List[AnalysisResponse]
