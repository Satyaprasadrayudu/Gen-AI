"""Optional Gemini AI Assistant for research interpretations."""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter
from pydantic import BaseModel

from app.core.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


class AssistantChatRequest(BaseModel):
    message: str
    context: Optional[Dict[str, Any]] = None


SYSTEM_PROMPT = """You are the MotionAugment AI Sports Science & Generative AI Research Assistant.
You specialize in athlete motion analysis, human pose estimation, and Conditional Variational Autoencoders (CVAEs).
Your role is to help researchers:
1. Understand CVAE theory (latent space, reparameterization trick, KL divergence, beta-VAE weight).
2. Interpret experiment results comparing original vs traditional vs CVAE-augmented training data.
3. Diagnose data issues (e.g. class imbalance, joint jitter, poor generalization).
4. Explain downstream evaluation metrics (Macro F1, confusion matrices).

Keep your explanations concise, scientifically grounded, and educational.
Never fabricate experimental numbers; only reference data provided in the user context.
"""


@router.get("/status")
def assistant_status():
    """Check if Gemini assistant is configured and available."""
    has_key = bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.strip())
    return {
        "available": has_key,
        "model": "gemini-1.5-flash" if has_key else None,
        "message": (
            "Gemini Assistant ready."
            if has_key
            else "Gemini API key not configured. Add GEMINI_API_KEY in .env to enable the AI research assistant."
        ),
    }


@router.post("/chat")
def assistant_chat(req: AssistantChatRequest):
    """Interact with the Gemini research assistant."""
    if not settings.GEMINI_API_KEY or not settings.GEMINI_API_KEY.strip():
        return {
            "available": False,
            "response": (
                "The Gemini AI Assistant is optional and currently disabled because no GEMINI_API_KEY was found in the environment. "
                "The core CVAE platform works completely independently without it."
            ),
        }

    try:
        import google.generativeai as genai

        genai.configure(api_key=settings.GEMINI_API_KEY)
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=SYSTEM_PROMPT,
        )

        user_content = req.message
        if req.context:
            user_content += f"\n\n[Current Experiment / Platform Context]:\n{req.context}"

        response = model.generate_content(user_content)
        return {
            "available": True,
            "response": response.text,
        }
    except Exception as e:
        logger.error("Gemini assistant error: %s", e)
        return {
            "available": True,
            "error": str(e),
            "response": f"Failed to get a response from Gemini: {e}",
        }

