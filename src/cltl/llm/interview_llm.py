"""An LLM implementation that lets us use two llms on the same port and makes uses the 'part of day and action ' interview 
style instead of letting the llms chat freely.

The writer LLM is the llama-server this class already talks to (Ministral, [cltl.llm] host). The slot LLM is a second
llama-server (Qwen, [cltl.llm] slot_host) that only extracts actions and fills slots.
"""
import logging
import threading
from typing import List, Optional, Tuple

from openai import OpenAI

from cltl.llm.llama_cpp import LLMImpl
from cltl.group2chatbot.part_action_interviewer import Actioninterviewer, ResponseWriter, EXAMPLE_DAYS, OUTPUT_FOLDER

logger = logging.getLogger(__name__)

_DEFAULT_SLOT_HOST = "http://localhost:8081"


class InterviewLLM(LLMImpl):
    @classmethod
    def from_config(cls, config_manager):
        config = config_manager.get_config("cltl.llm")

        def get(key, default=None):
            return config.get(key) if key in config else default

        kwargs = {}
        if "model" in config:
            kwargs["model"] = config.get("model")
        if "host" in config:
            kwargs["host"] = config.get("host")
        if "temperature" in config:
            kwargs["temperature"] = config.get_float("temperature")
        if "max_tokens" in config:
            kwargs["max_tokens"] = config.get_int("max_tokens")
        if "api_key" in config:
            kwargs["api_key"] = config.get("api_key")

        return cls(slot_host=get("slot_host", _DEFAULT_SLOT_HOST),
                   slot_model=get("slot_model", "slot"),
                   examples_folder=get("examples_folder", EXAMPLE_DAYS),
                   output_folder=get("output_folder", OUTPUT_FOLDER),
                   **kwargs)

    def __init__(self, slot_host: str = _DEFAULT_SLOT_HOST, slot_model: str = "slot",
                 examples_folder: str = EXAMPLE_DAYS, output_folder: str = OUTPUT_FOLDER, **kwargs):
        super().__init__(**kwargs)
        # llama-server serves one model and ignores the model name
        self._slot_client = OpenAI(base_url=f"{slot_host.rstrip('/')}/v1", api_key="no-key")
        self._slot_model = slot_model
        self._examples_folder = examples_folder
        self._output_folder = output_folder
        self._agent = None
        self._lock = threading.Lock()

    def respond(self, statement: str, history: List[Tuple[str, str]] = None,
                observations: List[str] = None) -> Optional[str]:
        logger.warning("respond: %r (history: %d)", statement, len(history or []))
        with self._lock:
            # LLMService passes an empty history for the first message of a scenario
            if self._agent is None or self._agent.done or not history:
                # a new conversation: the first message of the user is only the cue to greet
                writer = ResponseWriter(self._client, self._model)
                self._agent = Actioninterviewer(self._slot_client, self._slot_model, writer,
                                                self._examples_folder, self._output_folder)
                return self._agent.start()
            return self._agent.respond(statement)

    def respond_to_photo(self, observations):
        """Forward visual observations to the interviewer."""

        with self._lock:
            if self._agent is None or self._agent.done:
                return None

            return self._agent.respond_to_photo(observations)
