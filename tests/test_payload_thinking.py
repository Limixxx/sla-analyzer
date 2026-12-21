"""请求体构造：思考模式开关、附加字段合并、输出长度可配置。"""

from __future__ import annotations

import pytest

from bench.client import build_payload
from bench.config import ConfigError, RequestConfig, ServiceConfig, load_config
from bench.prompts import PromptFactory, RequestSpec


def _svc(**kw):
    base = dict(base_url="http://x:1", model="m", path="/v1/chat/completions")
    base.update(kw)
    return ServiceConfig(**base)


def test_thinking_disabled_by_default():
    payload = build_payload(_svc(), RequestConfig(), "hi", RequestSpec(8, 16))
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_thinking_can_be_enabled():
    req = RequestConfig(disable_thinking=False)
    payload = build_payload(_svc(), req, "hi", RequestSpec(8, 16))
    assert "chat_template_kwargs" not in payload


def test_custom_thinking_body_and_extra_body_merge():
    req = RequestConfig(
        thinking_body={"chat_template_kwargs": {"enable_thinking": False}},
        extra_body={"top_p": 0.95, "chat_template_kwargs": {"foo": 1}},
    )
    payload = build_payload(_svc(), req, "hi", RequestSpec(8, 16))
    assert payload["top_p"] == 0.95
    # thinking_body 后合并，深合并覆盖同名字段
    assert payload["chat_template_kwargs"] == {"foo": 1, "enable_thinking": False}


def test_max_tokens_follows_spec():
    req = RequestConfig(prompt_token_targets=[8], prompt_weights=[1.0])
    spec = PromptFactory(req).sample_spec()
    payload = build_payload(_svc(), req, "hi", spec)
    assert payload["max_tokens"] == spec.max_tokens


def test_output_length_is_configurable(tmp_path):
    cfg_file = tmp_path / "c.toml"
    cfg_file.write_text(
        """
[service]
base_url = "http://127.0.0.1:1"
[requests]
prompt_token_targets = [64]
prompt_weights = [1.0]
output_token_choices = [512]
output_weights = [1.0]
""",
        encoding="utf-8",
    )
    cfg = load_config(str(cfg_file))
    spec = PromptFactory(cfg.requests).sample_spec()
    assert spec.max_tokens == 512


def test_empty_thinking_body_when_disabled_is_invalid(tmp_path):
    cfg_file = tmp_path / "c.toml"
    cfg_file.write_text(
        """
[service]
base_url = "http://127.0.0.1:1"
[requests]
disable_thinking = true
thinking_body = { }
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_config(str(cfg_file))