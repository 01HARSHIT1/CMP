from app.config import settings


def wrap_user_prompt(user_prompt: str) -> str:
    prompt = user_prompt.strip()
    prefix = settings.base_prompt_prefix.strip()
    if not prompt:
        return prefix
    if prompt.lower().startswith(prefix.lower()):
        return prompt
    return f"{prefix}, {prompt}"
