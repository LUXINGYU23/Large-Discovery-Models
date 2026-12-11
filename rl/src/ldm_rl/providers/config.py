"""Load deployment-owned provider and model configuration without reading keys."""
import re
from dataclasses import make_dataclass
from pathlib import Path

import yaml

from .apis import API_DEFAULTS


class _Loader(yaml.SafeLoader):
    pass

_Loader.yaml_implicit_resolvers = {k: [(t, p) for t, p in v if t != "tag:yaml.org,2002:bool"] for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
_Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$", re.I), list("tTfF"))
ModelSpec = make_dataclass("ModelSpec", [
    ("id", str), ("context_window", int), ("max_output_tokens", int), ("thinking", str),
    ("reasoning_visibility", str), ("capabilities", dict), ("pi", dict),
], frozen=True, namespace={"__module__": __name__})
ProviderConfig = make_dataclass("ProviderConfig", [
    ("id", str), ("api", str), ("base_url", str), ("auth_scheme", str), ("key_file", Path | None),
    ("limits", dict), ("retry", dict), ("output_cap_field", str | None), ("models", dict[str, ModelSpec]),
], frozen=True, namespace={"__module__": __name__})

def _read_yaml(path: Path) -> dict:
    if not isinstance(data := yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader), dict):
        raise ValueError(f"{path}: expected a mapping")
    return data

def load_providers(path: Path) -> dict[str, ProviderConfig]:
    providers = {}
    for pid, raw in _read_yaml(path)["providers"].items():
        if not isinstance(pid, str) or not re.fullmatch(r"[a-z0-9-]+", pid):
            raise ValueError(f"invalid provider id: {pid!r}")
        api, auth = raw["api"], raw.get("auth", {})
        defaults = API_DEFAULTS.get(api, {})
        if (scheme := auth.get("scheme", defaults.get("auth_scheme"))) not in {"bearer", "x-api-key", "x-goog-api-key", "session", "none"}:
            raise ValueError(f"{pid}: unknown auth.scheme {scheme!r}")
        retry = {"max": 0, "base_delay_sec": 1, "max_delay_sec": 60, **raw.get("retry", {})}
        if scheme == "session" and retry["max"] != 0:
            raise ValueError(f"{pid}: session requires retry.max = 0")
        models = {}
        for mid, model in raw["models"].items():
            try:
                spec = ModelSpec(mid, *(model[k] for k in ("context_window", "max_output_tokens", "thinking", "reasoning_visibility", "capabilities", "pi")))
            except KeyError as exc:
                raise ValueError(f"{pid}/{mid}: missing required field {exc.args[0]}") from exc
            if not isinstance(spec.thinking, str):
                raise ValueError(f'{pid}/{mid}: thinking must be a string; use a quoted value such as "off"')
            if spec.reasoning_visibility not in {"plaintext", "summary", "encrypted", "none"}:
                raise ValueError(f"{pid}/{mid}: invalid reasoning_visibility")
            models[mid] = spec
        if not (base_url := raw.get("base_url", defaults.get("base_url"))):
            raise ValueError(f"{pid}: base_url required for {api}")
        kf = auth.get("key_file")
        providers[pid] = ProviderConfig(pid, api, base_url, scheme, Path(kf) if kf is not None else None,
                                        raw.get("limits", {}), retry, raw.get("output_cap_field", defaults.get("output_cap_field")), models)
    return providers

def resolve(providers, ref: str) -> tuple[ProviderConfig, ModelSpec]:
    pid, sep, mid = ref.partition("/")
    if not (sep and pid and mid):
        raise ValueError(f"expected provider/model reference, got {ref!r}")
    try:
        return providers[pid], providers[pid].models[mid]
    except KeyError as exc:
        raise ValueError(f"unknown provider/model reference: {ref!r}") from exc

def pi_models_entry(model: ModelSpec) -> dict:
    pi = dict(model.pi)
    if "thinking_level_map" in pi:
        pi["thinkingLevelMap"] = pi.pop("thinking_level_map")
    return {**pi, "id": model.id, "name": model.id, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": model.context_window, "maxTokens": model.max_output_tokens}

def load_deploy(path: Path) -> dict:
    data = _read_yaml(path)
    if not isinstance(root := data["data_root"], str):
        raise ValueError("data_root must be a string")
    expand = lambda v: v.replace("{data_root}", root) if isinstance(v, str) else ([expand(x) for x in v] if isinstance(v, list) else ({k: expand(x) for k, x in v.items()} if isinstance(v, dict) else v))
    return expand(data)
