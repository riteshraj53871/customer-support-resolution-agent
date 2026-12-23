"""Where agents get their model client. Every caller should use these, so the safety nets
(like recovering a mislabelled answer) are applied in one place."""
from app.agents.investigation import SUBMIT_TOOL
from app.llm.recovery import MislabelRecovery
from app.llm.types import LLMClient
from app.schemas.evidence import EvidenceSummary


def investigation_llm(inner: LLMClient) -> MislabelRecovery:
    """The model client the investigation agent should be given."""
    return MislabelRecovery(inner, final_tool_name=SUBMIT_TOOL, args_model=EvidenceSummary)
