"""Compatibility shim: the advisor lives in nirikshak.agent."""
from .agent.assistant import (  # noqa: F401
                              ACTIONS,
                              SYSTEM,
                              Advisor,
                              AssistantConfig,
                              QCAssistant,
                              extract_json,
                              policy_advice,
                              rule_advice,
)
from .agent.runner import LlamaRunner, RunnerConfig, parse_observer, render_chat  # noqa: F401
