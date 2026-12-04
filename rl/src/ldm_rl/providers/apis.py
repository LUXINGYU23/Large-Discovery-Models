"""Pi API defaults; base URLs are the direct upstream endpoints."""

API_DEFAULTS = {
    "openai-responses": {
        "base_url": "https://api.openai.com/v1",
        "auth_scheme": "bearer",
        "output_cap_field": "max_output_tokens",
    },
    "openai-completions": {
        "base_url": "https://api.openai.com/v1",
        "auth_scheme": "bearer",
        "output_cap_field": "max_completion_tokens",
    },
    "anthropic-messages": {
        "base_url": "https://api.anthropic.com",
        "auth_scheme": "x-api-key",
        "output_cap_field": "max_tokens",
    },
    "google-generative-ai": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "auth_scheme": "x-goog-api-key",
        "output_cap_field": "generationConfig.maxOutputTokens",
    },
}
