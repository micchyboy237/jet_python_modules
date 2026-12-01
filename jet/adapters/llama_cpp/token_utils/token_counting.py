from collections.abc import Mapping
from typing import Any, Dict, List, Literal, TypedDict, Union, overload

from jet.adapters.llama_cpp.config import LLM_MODEL
from jet.logger import logger

from .tokenizer_management import get_tokenizer


class InputTokensResponse(TypedDict):
    input_tokens: int
    object: str


def _template_token_count(
    tokenizer,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]] | None = None,
) -> int:
    """Token count of messages rendered through the chat template."""
    res = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,  # ask for a plain list of ids
    )

    # Safety net: some versions still return BatchEncoding / dict
    if isinstance(res, Mapping) or hasattr(res, "input_ids"):
        res = res["input_ids"]

    # Safety net: batched output [[...]]
    if res and isinstance(res[0], list):
        res = res[0]

    # logger.debug(f"[token_count] template tokens={len(res)} for {len(messages)} msg(s)")
    return len(res)


def _count_single_message(
    tokenizer,
    msg: Dict[str, Any],
    tools: List[Dict[str, Any]] | None = None,
    add_special: bool = False,
) -> int:
    """Template count for one message, with a logged fallback to raw text."""
    try:
        return _template_token_count(tokenizer, [msg], tools)
    except Exception as e:
        role = msg.get("role")
        logger.warning(
            f"[token_count] template failed for role={role}: {e}. "
            "Falling back to content-only count."
        )
        count = len(
            tokenizer.encode(
                msg.get("content", "") or "",
                add_special_tokens=add_special,
            )
        )
        logger.debug(f"[token_count] fallback tokens={count} for role={role}")
        return count


@overload
def count_tokens(
    content: Union[str, List[Union[int, str, List[int], Dict[str, str]]]],
    add_special: bool = False,
    base_url: str | None = None,
    model: str | None = None,
    tools: List[Dict[str, Any]] | None = None,
    use_server: bool = False,
    prevent_total: Literal[False] = False,
    auto_fallback: bool = True,
    **kwargs,
) -> int: ...


@overload
def count_tokens(
    content: Union[str, List[Union[int, str, List[int], Dict[str, str]]]],
    add_special: bool = False,
    base_url: str | None = None,
    model: str | None = None,
    tools: List[Dict[str, Any]] | None = None,
    use_server: bool = False,
    prevent_total: Literal[True] = ...,
    auto_fallback: bool = True,
    **kwargs,
) -> List[int]: ...


def count_tokens(
    content: Union[str, List[Union[int, str, List[int], Dict[str, str]]]],
    add_special: bool = False,
    base_url: str | None = None,
    model: str | None = None,
    tools: List[Dict[str, Any]] | None = None,
    use_server: bool = False,
    prevent_total: bool = False,
    auto_fallback: bool = True,
    **kwargs,
) -> Union[int, List[int]]:
    """
    Count tokens using local tokenizer by default, with intelligent detection.
    If use_server=True and server is unavailable, falls back to local if auto_fallback=True.
    """
    if model is None:
        model = LLM_MODEL

    if use_server:
        from .server_health import is_server_available

        if is_server_available(base_url):
            from .server_interaction import count_tokens as server_count_tokens

            return server_count_tokens(
                content, add_special, base_url, model, tools, prevent_total, **kwargs
            )
        else:
            logger.warning(f"Server not available at {base_url}, falling back to local")
            if not auto_fallback:
                raise ConnectionError("Server not available and auto_fallback disabled")

    tokenizer = get_tokenizer(model)

    # --- Plain string ---
    if isinstance(content, str):
        return len(tokenizer.encode(content, add_special_tokens=add_special))

    # --- List inputs ---
    if isinstance(content, list):
        if not content:
            return [] if prevent_total else 0

        # List of chat messages
        if all(
            isinstance(item, dict) and "role" in item and "content" in item
            for item in content
        ):
            if prevent_total:
                counts = [
                    _count_single_message(tokenizer, msg, tools, add_special)
                    for msg in content
                ]
                # logger.debug(f"[token_count] per-message counts={counts}")
                return counts

            try:
                return _template_token_count(tokenizer, content, tools)
            except Exception as e:
                # logger.warning(
                #     f"Chat template failed, falling back to concatenation: {e}"
                # )
                combined = " ".join(msg.get("content", "") or "" for msg in content)
                return len(tokenizer.encode(combined, add_special_tokens=add_special))

        # List of strings
        if all(isinstance(item, str) for item in content):
            token_counts = [
                len(tokenizer.encode(text, add_special_tokens=add_special))
                for text in content
            ]
            return token_counts if prevent_total else sum(token_counts)

        # Anything else (e.g. list of token ids)
        return len(content)

    # --- Single chat message ---
    if isinstance(content, dict):
        if "role" in content and "content" in content:
            return _count_single_message(tokenizer, content, tools, add_special)

        logger.warning(
            f"Unsupported content type: {type(content)}. Dict keys: {list(content.keys())}"
        )
        return 0

    logger.warning(f"Unsupported content type: {type(content)}")
    return 0


def count_chat_tokens(
    messages: List[Dict[str, str]],
    model: str | None = None,
    base_url: str | None = None,
    tools: List[Dict[str, Any]] | None = None,
    use_server: bool = False,
    **kwargs,
) -> InputTokensResponse:
    """
    Count tokens using local tokenizer by default, or /v1/chat/completions/input_tokens endpoint.
    """
    if model is None:
        model = LLM_MODEL

    if use_server:
        from .server_interaction import count_chat_tokens as server_count_chat_tokens

        return server_count_chat_tokens(messages, model, base_url, tools, **kwargs)

    tokenizer = get_tokenizer(model)
    try:
        return InputTokensResponse(
            input_tokens=_template_token_count(tokenizer, messages, tools),
            object="input_tokens",
        )
    except Exception as e:
        logger.error(f"Local chat template failed: {e}")
        raise


def count_raw_tokens(
    input_text: str,
    model: str | None = None,
    base_url: str | None = None,
    use_server: bool = False,
    **kwargs,
) -> InputTokensResponse:
    """
    Count tokens using local tokenizer by default, or /v1/responses/input_tokens endpoint.
    """
    if model is None:
        model = LLM_MODEL
    if use_server:
        from .server_interaction import count_tokens_raw as server_count_tokens_raw

        return InputTokensResponse(
            input_tokens=server_count_tokens_raw(input_text, model, base_url, **kwargs),
            object="input_tokens",
        )
    tokenizer = get_tokenizer(model)
    return InputTokensResponse(
        input_tokens=len(tokenizer.encode(input_text)),
        object="input_tokens",
    )


def count_tokens_with_template(
    messages: List[Dict[str, str]],
    model: str | None = None,
    base_url: str | None = None,
    tools: List[Dict[str, Any]] | None = None,
    use_server: bool = False,
    **kwargs,
) -> int:
    """
    Convenience function that returns just the token count from chat endpoint.
    """
    result = count_chat_tokens(
        messages,
        model=model,
        base_url=base_url,
        tools=tools,
        use_server=use_server,
        **kwargs,
    )
    return result["input_tokens"]


def count_tokens_raw(
    input_text: str,
    model: str | None = None,
    base_url: str | None = None,
    use_server: bool = False,
    **kwargs,
) -> int:
    """
    Convenience function that returns just the token count from raw endpoint.
    """
    result = count_raw_tokens(
        input_text,
        model=model,
        base_url=base_url,
        use_server=use_server,
        **kwargs,
    )
    return result["input_tokens"]
