import time
import logging
import itertools
import math
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import (APIRouter,Depends,HTTPException,UploadFile,File,status)
from backend.app.schemas.analysis import AnalysisRequest, AnalysisResponse
from backend.app.core.dependencies import get_predictor, get_llm_analyst
from backend.app.core.config import settings
from backend.app.services.email_parser import EmailParser
from backend.app.services.url_analyzer import URLAnalyzer
from backend.app.services.threat_scorer import ThreatScorer
from backend.app.services.ocr_service import OCRService
from backend.app.rules.engine import RuleEngine

logger = logging.getLogger("phishing_platform")
router = APIRouter()
_scan_ids = itertools.count(1)
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg"}
MAX_ANALYZED_URLS = 10

async def _read_limited(file: UploadFile,max_bytes: int) -> bytes:
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413,detail="Uploaded file exceeds the configured size limit.")
    return data
    
async def run_pipeline_and_save(
    text_content: str,
    raw_eml: Optional[str],
    is_eml: bool,
    sender: str,
    reply_to: str,
    subject: str,
    urls: List[str],
    attachments: List[dict],
    headers: dict,
    predictor,
    llm_analyst
):

    t0 = time.perf_counter()

    # Apply the same URL limit to both URL analysis and rule evaluation.
    analyzed_urls = (urls or [])[:MAX_ANALYZED_URLS]

    url_findings = [
        URLAnalyzer.analyze_url(url)
        for url in analyzed_urls
    ]

    email_data = {
        "body": text_content,
        "subject": subject,
        "urls": analyzed_urls,
        "attachments": attachments,
        "sender": sender,
        "reply_to": reply_to,
    }

    triggered_rules = RuleEngine.evaluate_rules(email_data)

    model_input = (
        f"Subject: {subject}\n\n{text_content}"
        if subject
        else text_content
    )

    # Run trained model inference.
    try:
        probabilities = predictor.predict_bert(model_input)

        if probabilities is None or len(probabilities) != 2:
            raise ValueError(
                "Model must return exactly two probabilities: ham and spam."
            )

        ham_probability = float(probabilities[0])
        spam_probability = float(probabilities[1])

        if not (
            math.isfinite(ham_probability)
            and math.isfinite(spam_probability)
        ):
            raise ValueError(
                "Model returned non-finite probabilities."
            )

        if not (
            0.0 <= ham_probability <= 1.0
            and 0.0 <= spam_probability <= 1.0
        ):
            raise ValueError(
                "Model probabilities must be between 0 and 1."
            )

    except Exception as exc:
        logger.exception("Model inference unavailable")

        raise HTTPException(
            status_code=503,
            detail="Trained phishing model is unavailable."
        ) from exc

    # Convert probability (0-1) into percentage (0-100).
    spam_score = spam_probability * 100.0

    # Calculate heuristic composite risk index.
    score = ThreatScorer.compute_risk_score(
        spam_score,
        triggered_rules,
        url_findings
    )

    # Token attribution is supplementary.
    # Failure here should not prevent the main analysis.
    try:
        token_attributions = predictor.get_token_importance(
            model_input,
            top_k=30
        )
    except Exception:
        logger.exception("Token attribution generation failed")
        token_attributions = []

    # Generate natural-language security explanation.
    llm_report = await llm_analyst.analyze_threat(
        verdict=score["verdict"],
        risk_score=score["risk_score"],
        rules=[
            rule.model_dump()
            for rule in triggered_rules
        ],
        urls=url_findings,
        headers=headers,
        email_text=text_content
    )

    processing_time = time.perf_counter() - t0

    return {
        "id": next(_scan_ids),
        "text": text_content,
        "raw_eml": raw_eml,
        "prediction_label": score["verdict"],
        "risk_score": score["risk_score"],
        "model_version": (
            f"DistilBERT:{predictor.model_version}"
            " + heuristic-rules + URL-heuristics"
        ),
        "processing_time": processing_time,
        "created_at": datetime.now(timezone.utc),
        "rules_triggered": triggered_rules,
        "url_findings": url_findings,
        "token_attributions": token_attributions,
        "llm_report": llm_report,
    }


@router.post(
    "/email",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED
)
async def analyze_email_json(
    request: AnalysisRequest,
    predictor=Depends(get_predictor),
    llm_analyst=Depends(get_llm_analyst)
):

    parsed = EmailParser.parse_raw_text(request.text)

    return await run_pipeline_and_save(
        parsed["body"],
        request.raw_eml,
        parsed["is_eml"],
        parsed["sender"],
        parsed["reply_to"],
        parsed["subject"],
        parsed["urls"],
        parsed["attachments"],
        parsed["headers"],
        predictor,
        llm_analyst
    )


@router.post(
    "/email/upload",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED
)
async def analyze_email_upload(
    file: UploadFile = File(...),
    predictor=Depends(get_predictor),
    llm_analyst=Depends(get_llm_analyst)
):

    if not file.filename or not file.filename.lower().endswith(".eml"):
        raise HTTPException(
            status_code=415,
            detail="Only .eml files are accepted."
        )

    content = await _read_limited(
        file,
        settings.MAX_UPLOAD_BYTES
    )

    try:
        content_str = content.decode(
            "utf-8",
            errors="replace"
        )

        parsed = EmailParser.parse_eml(content_str)

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Unable to parse the uploaded EML file."
        ) from exc

    return await run_pipeline_and_save(
        parsed["body"],
        content_str,
        True,
        parsed["sender"],
        parsed["reply_to"],
        parsed["subject"],
        parsed["urls"],
        parsed["attachments"],
        parsed["headers"],
        predictor,
        llm_analyst
    )


@router.post(
    "/screenshot",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED
)
async def analyze_screenshot(
    file: UploadFile = File(...),
    predictor=Depends(get_predictor),
    llm_analyst=Depends(get_llm_analyst)
):

    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only PNG and JPEG images are accepted."
        )

    image_bytes = await _read_limited(
        file,
        settings.MAX_UPLOAD_BYTES
    )

    extracted = OCRService.extract_text_from_bytes(
        image_bytes
    )

    if not extracted or extracted.startswith("[OCR Error"):
        raise HTTPException(
            status_code=400,
            detail=extracted or "No text extracted."
        )

    parsed = EmailParser.parse_raw_text(extracted)

    return await run_pipeline_and_save(
        parsed["body"],
        f"[Extracted via OCR]\n{extracted}",
        False,
        parsed["sender"],
        parsed["reply_to"],
        parsed["subject"],
        parsed["urls"],
        [],
        parsed["headers"],
        predictor,
        llm_analyst
    )
