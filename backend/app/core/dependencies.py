from backend.app.ml.inference.predictor import Predictor
from backend.app.llm.client import LLMAnalyst

predictor = None
llm_analyst = None

def get_predictor() -> Predictor:
    global predictor
    if predictor is None:
        predictor = Predictor()
    return predictor

def get_llm_analyst() -> LLMAnalyst:
    global llm_analyst
    if llm_analyst is None:
        try:
            llm_analyst = LLMAnalyst()
        except Exception as exc:
            logger.exception("LLM analyst initialization failed")
            raise HTTPException(status_code=503,detail="LLM analysis service is unavailable.") from exc
    return llm_analyst
