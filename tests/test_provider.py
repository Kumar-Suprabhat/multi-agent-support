"""Provider abstraction: tier resolution, backend selection and response validation."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

from support_agent.config.constants import ModelBackend, ModelTier
from support_agent.config.settings import Settings
from support_agent.providers import ModelProvider, ProviderError


def build_test_settings(**setting_overrides) -> Settings:
    default_settings = {
        "model_backend": ModelBackend.OPENROUTER,
        "openrouter_api_key": "key",
        "vllm_api_key": "key",
        "vllm_model_strong": "qwen",
    }
    return Settings(_env_file=None, **{**default_settings, **setting_overrides})


def build_completion_response(
    content="hi", tool_calls=None, finish_reason="stop", usage=None, **extra_message_fields
):
    message = SimpleNamespace(
        content=content, tool_calls=tool_calls, refusal=None, **extra_message_fields
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=usage,
        model="served-model",
    )


def build_provider_with_mock_client(response, **setting_overrides):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = response
    provider = ModelProvider(build_test_settings(**setting_overrides), client=mock_client)
    return provider, mock_client


def build_raw_tool_call(arguments='{"order_id": "#W1"}'):
    return SimpleNamespace(
        id="call_1", function=SimpleNamespace(name="get_order_details", arguments=arguments)
    )


def test_tiers_resolve_on_openrouter():
    provider, _mock_client = build_provider_with_mock_client(build_completion_response())
    assert provider.resolve_model_name(ModelTier.CHEAP) == "anthropic/claude-haiku-5.5"
    assert provider.resolve_model_name(ModelTier.STRONG) == "anthropic/claude-opus-5.5"


def test_backend_switch_changes_model_without_call_site_change():
    provider, _mock_client = build_provider_with_mock_client(
        build_completion_response(), model_backend=ModelBackend.VLLM
    )
    assert provider.resolve_model_name(ModelTier.STRONG) == "qwen"


def test_unconfigured_tier_raises():
    provider, _mock_client = build_provider_with_mock_client(
        build_completion_response(), model_backend=ModelBackend.VLLM
    )
    with pytest.raises(ProviderError):
        provider.resolve_model_name(ModelTier.CHEAP)


def test_missing_key_raises_before_any_call():
    with pytest.raises(ProviderError):
        ModelProvider(build_test_settings(openrouter_api_key=""))


def test_openrouter_request_pins_provider_and_enables_caching():
    provider, mock_client = build_provider_with_mock_client(build_completion_response())
    provider.complete_chat(
        ModelTier.STRONG, [{"role": "user", "content": "x"}], reasoning_effort="medium"
    )
    request_body = mock_client.chat.completions.create.call_args.kwargs["extra_body"]
    assert request_body["provider"] == {"only": ["anthropic"], "allow_fallbacks": False}
    assert request_body["cache_control"] == {"type": "ephemeral"}
    assert request_body["reasoning"] == {"effort": "medium"}


def test_vllm_request_has_no_openrouter_fields():
    provider, mock_client = build_provider_with_mock_client(
        build_completion_response(), model_backend=ModelBackend.VLLM
    )
    provider.complete_chat(
        ModelTier.STRONG, [{"role": "user", "content": "x"}], reasoning_effort="medium"
    )
    assert "extra_body" not in mock_client.chat.completions.create.call_args.kwargs


def test_no_sampling_parameters_are_sent():
    provider, mock_client = build_provider_with_mock_client(build_completion_response())
    provider.complete_chat(ModelTier.STRONG, [{"role": "user", "content": "x"}])
    request_fields = mock_client.chat.completions.create.call_args.kwargs
    assert not {"temperature", "top_p", "top_k", "seed"} & set(request_fields)


def test_usage_and_billed_cost_are_parsed():
    raw_usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=20,
        cost=0.05,
        prompt_tokens_details=SimpleNamespace(cached_tokens=80, cache_write_tokens=10),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=5),
    )
    provider, _mock_client = build_provider_with_mock_client(
        build_completion_response(usage=raw_usage)
    )
    completion = provider.complete_chat(ModelTier.MID, [])
    assert completion.usage.input_tokens == 100
    assert completion.usage.cache_read_tokens == 80
    assert completion.usage.cache_write_tokens == 10
    assert completion.usage.reasoning_tokens == 5
    assert completion.usage.cost_usd == 0.05


def test_missing_cost_stays_none_rather_than_zero():
    raw_usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
    provider, _mock_client = build_provider_with_mock_client(
        build_completion_response(usage=raw_usage)
    )
    assert provider.complete_chat(ModelTier.MID, []).usage.cost_usd is None


def test_tool_calls_and_reasoning_are_returned():
    reasoning_details = [{"type": "reasoning.encrypted", "data": "abc"}]
    provider, _mock_client = build_provider_with_mock_client(
        build_completion_response(
            content=None,
            tool_calls=[build_raw_tool_call()],
            reasoning_details=reasoning_details,
        )
    )
    completion = provider.complete_chat(ModelTier.STRONG, [])
    assert completion.tool_calls[0].arguments == {"order_id": "#W1"}
    assert completion.reasoning_details == reasoning_details


@pytest.mark.parametrize(
    "response",
    [
        build_completion_response(finish_reason="content_filter"),
        build_completion_response(finish_reason="length"),
        build_completion_response(content=None),
        build_completion_response(content=None, tool_calls=[build_raw_tool_call("{not json")]),
        SimpleNamespace(choices=None, error={"message": "upstream"}),
    ],
    ids=["refused", "truncated", "empty", "bad-tool-json", "error-body"],
)
def test_unusable_responses_raise(response):
    provider, _mock_client = build_provider_with_mock_client(response)
    with pytest.raises(ProviderError):
        provider.complete_chat(ModelTier.STRONG, [])


OPENAI_TEST_SETTINGS = {
    "model_backend": ModelBackend.OPENAI,
    "openai_api_key": "key",
    "openai_model_strong": "gpt-test",
    "openai_strong_input_usd_per_million_tokens": 5.0,
    "openai_strong_cached_input_usd_per_million_tokens": 0.5,
    "openai_strong_output_usd_per_million_tokens": 30.0,
}


def test_openai_request_uses_its_own_token_limit_and_effort_fields():
    provider, mock_client = build_provider_with_mock_client(
        build_completion_response(), **OPENAI_TEST_SETTINGS, openai_send_reasoning_effort=True
    )
    provider.complete_chat(ModelTier.STRONG, [], reasoning_effort="medium")
    request_fields = mock_client.chat.completions.create.call_args.kwargs
    assert request_fields["model"] == "gpt-test"
    assert request_fields["max_completion_tokens"] == 16000
    assert request_fields["reasoning_effort"] == "medium"
    assert "max_tokens" not in request_fields
    assert "extra_body" not in request_fields


def test_openai_effort_is_off_by_default():
    provider, mock_client = build_provider_with_mock_client(
        build_completion_response(), **OPENAI_TEST_SETTINGS
    )
    provider.complete_chat(ModelTier.STRONG, [], reasoning_effort="medium")
    assert "reasoning_effort" not in mock_client.chat.completions.create.call_args.kwargs


def test_openrouter_still_sends_max_tokens():
    provider, mock_client = build_provider_with_mock_client(build_completion_response())
    provider.complete_chat(ModelTier.STRONG, [])
    request_fields = mock_client.chat.completions.create.call_args.kwargs
    assert request_fields["max_tokens"] == 16000
    assert "max_completion_tokens" not in request_fields


def test_openai_cost_charges_cached_input_at_its_own_rate():
    raw_usage = SimpleNamespace(
        prompt_tokens=1_000_000,
        completion_tokens=100_000,
        prompt_tokens_details=SimpleNamespace(cached_tokens=400_000),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=50_000),
    )
    provider, _mock_client = build_provider_with_mock_client(
        build_completion_response(usage=raw_usage), **OPENAI_TEST_SETTINGS
    )
    completion = provider.complete_chat(ModelTier.STRONG, [])
    # 600k uncached at $5 + 400k cached at $0.50 + 100k output at $30.
    assert completion.usage.cost_usd == pytest.approx(3.0 + 0.2 + 3.0)


def test_openai_cost_stays_none_when_no_usage_is_reported():
    provider, _mock_client = build_provider_with_mock_client(
        build_completion_response(usage=None), **OPENAI_TEST_SETTINGS
    )
    assert provider.complete_chat(ModelTier.STRONG, []).usage.cost_usd is None


def test_openai_missing_price_fails_before_any_paid_call():
    settings_without_price = {
        **OPENAI_TEST_SETTINGS,
        "openai_strong_output_usd_per_million_tokens": None,
    }
    provider, mock_client = build_provider_with_mock_client(
        build_completion_response(), **settings_without_price
    )
    with pytest.raises(ProviderError, match="OPENAI_STRONG_OUTPUT_USD_PER_MILLION_TOKENS"):
        provider.validate_tier_configuration(ModelTier.STRONG)
    with pytest.raises(ProviderError):
        provider.complete_chat(ModelTier.STRONG, [])
    mock_client.chat.completions.create.assert_not_called()


def test_validate_tier_configuration_needs_no_prices_on_other_backends():
    provider, _mock_client = build_provider_with_mock_client(build_completion_response())
    provider.validate_tier_configuration(ModelTier.STRONG)


def test_blank_optional_setting_in_env_file_means_not_set(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_STRONG_INPUT_USD_PER_MILLION_TOKENS=\n", encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.openai_strong_input_usd_per_million_tokens is None


def test_api_errors_become_provider_errors():
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.APIConnectionError(request=MagicMock())
    provider = ModelProvider(build_test_settings(), client=mock_client)
    with pytest.raises(ProviderError):
        provider.complete_chat(ModelTier.STRONG, [])
