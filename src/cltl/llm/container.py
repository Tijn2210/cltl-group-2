import logging

from cltl.combot.infra.container import InfraContainer
from cltl.combot.infra.di_container import singleton

from cltl.llm.api import LLM
from cltl.llm.interview_llm import InterviewLLM      # import was replaced to ours
from cltl.llm.service import LLMService

logger = logging.getLogger(__name__)


class LLMContainer(InfraContainer):
    @property
    @singleton
    def llm(self) -> LLM:
        logger.info("Starting interview LLM through llama_cpp")
        return InterviewLLM.from_config(self.config_manager)

    @property
    @singleton
    def llm_service(self) -> LLMService:
        return LLMService.from_config(self.llm, self.event_bus, self.resource_manager, self.config_manager)

    def start(self):
        logger.info("Start LLM")
        super().start()
        self.llm_service.start()

    def stop(self):
        try:
            logger.info("Stop LLM")
            self.llm_service.stop()
        finally:
            super().stop()
