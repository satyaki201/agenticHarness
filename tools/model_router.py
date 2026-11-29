from pathlib import Path
from typing import Any

import yaml


MODELS_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "models.yaml"


def get_model_for_category(category: str) -> str:
    with MODELS_CONFIG_PATH.open(encoding="utf-8") as config_file:
        config: Any = yaml.safe_load(config_file)

    models = config.get("models") if isinstance(config, dict) else None
    if not isinstance(models, list):
        raise ValueError(f"Model configuration at {MODELS_CONFIG_PATH} must contain a 'models' list.")

    matching_models = [
        model["name"]
        for model in models
        if isinstance(model, dict)
        and model.get("type") == "llm"
        and isinstance(model.get("name"), str)
        and isinstance(model.get("categories"), list)
        and category in model["categories"]
    ]

    if not matching_models:
        raise LookupError(f"No LLM configured for category '{category}'.")
    if len(matching_models) > 1:
        raise LookupError(f"Multiple LLMs configured for category '{category}'; model selection is ambiguous.")

    return matching_models[0]
