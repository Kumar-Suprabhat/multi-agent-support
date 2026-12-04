"""Run the API service: `python -m support_agent.api` (`make api`). Needs Postgres running."""

import logging
import sys

import uvicorn
from pydantic import ValidationError

from support_agent.api.app import create_app
from support_agent.config.settings import get_settings
from support_agent.observability.tracing import (
    TracingConfigurationError,
    configure_logging,
    configure_tracing,
    shutdown_tracing,
)

logger = logging.getLogger(__name__)

API_SERVICE_NAME = "support-agent-api"
EXIT_CODE_SUCCESS = 0
EXIT_CODE_SETUP_FAILED = 2


def main() -> int:
    """Serve the API until stopped.

    Returns:
        A process exit code.
    """
    configure_logging()
    try:
        settings = get_settings()
        tracer_provider = configure_tracing(settings, API_SERVICE_NAME)
    except (TracingConfigurationError, ValidationError) as error:
        logger.error("main | the API could not start: %s", error)
        return EXIT_CODE_SETUP_FAILED
    try:
        uvicorn.run(create_app(), host=settings.api_host, port=settings.api_port)
    finally:
        shutdown_tracing(tracer_provider)
    return EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
