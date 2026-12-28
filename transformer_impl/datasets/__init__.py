DATASET_REGISTRY = {}

DATASET_CATEGORIES = {
    "Pre-training": [
        "tinyshakespeare", "wikitext2", "wikitext103", "tinystories", "fineweb",
        "openwebtext", "cosmopedia", "smollm_corpus", "pg19", "c4_en", "wikipedia", "the_stack_smol",
        "pretrain_diverse", "pretrain_chatgpt_bilingual",
    ],
    "SFT / Chat / Code": [
        "alpaca_cleaned", "oasst1", "dolly", "ultrachat", "slimorca", "openhermes", "codealpaca",
        "chatbot_diverse", "sft_chatgpt_bilingual",
    ],
    "Reasoning / CoT": [
        "reasoning_synth", "chatbot_reasoning", "gsm8k", "gsm8k_cot", "math", "mbpp",
        "openr1_math", "bespoke_stratos", "metamathqa", "numina_math", "orca_math",
    ],
    "Alignment / Preference": [
        "ultrafeedback", "hh_rlhf", "orca_dpo", "helpsteer2", "dpo_chatgpt_bilingual",
    ],
    "Cybersecurity": [
        "pretrain_cybersec", "sft_cybersec", "dpo_cybersec", "grpo_cybersec",
        "sft_cyber_agent", "dpo_cyber_agent", "grpo_cyber_agent",
    ],
}


def register_dataset(name):
    def decorator(cls):
        DATASET_REGISTRY[name] = cls
        return cls
    return decorator


def get_dataset_preparer(name):
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASET_REGISTRY.keys())}")
    return DATASET_REGISTRY[name]


from .tokenizer import train_bpe_tokenizer, CharTokenizer, BPETokenizer, REASONING_SPECIAL_TOKENS
from .tinyshakespeare import TinyShakespearePreparer
from .wikitext import WikiText2Preparer, WikiText103Preparer

from .tinystories import TinyStoriesPreparer
from .fineweb import FineWebPreparer
from .alpaca_sft import AlpacaCleanedPreparer
from .oasst_sft import OASST1Preparer
from .dolly_sft import DollyPreparer
from .hh_rlhf import HHRlhfPreparer
from .ultrafeedback import UltraFeedbackPreparer
from .gsm8k import GSM8KPreparer
from .math_dataset import MATHPreparer
from .mbpp import MBPPPreparer
from .reasoning_synth import ReasoningSynthPreparer
from .chatbot_reasoning import ChatbotReasoningPreparer
from .chatgpt_diverse import PretrainDiversePreparer, ChatbotDiversePreparer
from .chatgpt_bilingual import (
    PretrainChatGPTBilingualPreparer,
    SFTChatGPTBilingualPreparer,
    DPOChatGPTBilingualPreparer,
)
from .cybersecurity import (
    PretrainCyberSecPreparer,
    SFTCyberSecPreparer,
    DPOCyberSecPreparer,
    GRPOCyberSecPreparer,
)
from .cyber_agent import (
    SFTCyberAgentPreparer,
    DPOCyberAgentPreparer,
    GRPOCyberAgentPreparer,
)
from . import catalog_extra  # registers 19 additional open-source datasets
