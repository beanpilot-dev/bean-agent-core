"""Default registry for the request-scoped model loop."""

from .analysis import ANALYTICS_TOOLS
from .attachments import ATTACHMENT_TOOLS
from .proposals import TRANSACTION_TOOLS

MODEL_TOOLS = [*ANALYTICS_TOOLS, *ATTACHMENT_TOOLS, *TRANSACTION_TOOLS]
