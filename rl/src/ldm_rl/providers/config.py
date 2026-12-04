"""Load deployment-owned provider and model configuration without reading keys."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .apis import API_DEFAULTS


# YAML 1.2 boolean spelling preserves Pi's thinking level `off` as a string.
class _Loader(yaml.SafeLoader):
    pass


_Loader.yaml_implicit_resolvers = {
    key: [(tag, pattern) for tag, pattern in resolvers if tag != "tag:yaml.org,2002:bool"]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$", re.I), list("tTfF"))


@dataclass(frozen=True)
class ModelSpec:
    id: str
    context_window: int
    max_output_tokens: int
    thinking: str
    reasoning_visibility: str
    capabilities: dict
    pi: dict


@dataclass(frozen=True)
class ProviderConfig:
    id: str
    api: str
    base_url: str
    auth_scheme: str
    key_file: Path | None
    limits: dict
    retry: dict
    output_cap_field: str | None
    models: dict[str, ModelSpec]


def _read_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.load(stream, Loader=_Loader)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return data


def load_providers(path: Path) -> dict[str, ProviderConfig]:
    data = _read_yaml(path)
    providers = {}
    for provider_id, raw in data["providers"].items():
        if not isinstance(provider_id, str) or not re.fullmatch(r"[a-z0-9-]+", provider_id):
            raise ValueError(f"invalid provider id: {provider_id!r}")
        api = raw["api"]
        defaults = API_DEFAULTS.get(api, {})
        auth = raw.get("auth", {})
        scheme = auth.get("scheme", defaults.get("auth_scheme"))
        if scheme not in {"bearer", "x-api-key", "x-goog-api-key", "session", "none"}:
            raise ValueError(f"{provider_id}: unknown auth.scheme {scheme!r}")
        retry = {"max": 0, "base_delay_sec": 1, "max_delay_sec": 60, **raw.get("retry", {})}
        if scheme == "session" and retry["max"] != 0:
            raise ValueError(f"{provider_id}: session requires retry.max = 0")
        models = {}
        for model_id, model in raw["models"].items():
            try:
                spec = ModelSpec(id=model_id, **{key: model[key] for key in (
                    "context_window", "max_output_tokens", "thinking", "reasoning_visibility", "capabilities", "pi"
                )})
            except KeyError as exc:
                raise ValueError(f"{provider_id}/{model_id}: missing required field {exc.args[0]}") from exc
            if not isinstance(spec.thinking, str):
                raise ValueError(
                    f'{provider_id}/{model_id}: thinking must be a string; use a quoted value such as "off"'
                )
            if spec.reasoning_visibility not in {"plaintext", "summary", "encrypted", "none"}:
                raise ValueError(f"{provider_id}/{model_id}: invalid reasoning_visibility")
            models[model_id] = spec
        base_url = raw.get("base_url", defaults.get("base_url"))
        if not base_url:
            raise ValueError(f"{provider_id}: base_url required for {api}")
        key_file = auth.get("key_file")
        providers[provider_id] = ProviderConfig(
            id=provider_id, api=api, base_url=base_url, auth_scheme=scheme,
            key_file=Path(key_file) if key_file is not None else None,
            limits=raw.get("limits", {}), retry=retry,
            output_cap_field=raw.get("output_cap_field", defaults.get("output_cap_field")), models=models,
        )
    return providers


def resolve(providers, ref: str) -> tuple[ProviderConfig, ModelSpec]:
    """Resolve an exact provider/model reference, retaining slashes in model IDs."""
    provider_id, separator, model_id = ref.partition("/")
    if not separator or not provider_id or not model_id:
        raise ValueError(f"expected provider/model reference, got {ref!r}")
    try:
        provider = providers[provider_id]
        return provider, provider.models[model_id]
    except KeyError as exc:
        raise ValueError(f"unknown provider/model reference: {ref!r}") from exc


def pi_models_entry(model: ModelSpec) -> dict:
    """Translate model metadata into one Pi models.json entry."""
    pi = dict(model.pi)
    if "thinking_level_map" in pi:
        pi["thinkingLevelMap"] = pi.pop("thinking_level_map")
    return {
        **pi,
        "id": model.id,
        "name": model.id,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": model.context_window,
        "maxTokens": model.max_output_tokens,
    }


def load_deploy(path: Path) -> dict:
    """Load deploy YAML and expand the literal {data_root} in string values."""
    data = _read_yaml(path)
    data_root = data["data_root"]
    if not isinstance(data_root, str):
        raise ValueError("data_root must be a string")

    def expand(value):
        if isinstance(value, str):
            return value.replace("{data_root}", data_root)
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        return value

    return expand(data)
