from copy import deepcopy
from unittest.mock import Mock

import pytest
from engine.llm_client import SJTUClient


@pytest.mark.parametrize("system", ["", "Return an object.", "Return JSON only."])
def test_json_protocol_without_editing_history(monkeypatch,system):
    monkeypatch.setenv("LLM_STRICT_JSON","1")
    client=SJTUClient(api_key="test",base_url="http://localhost:1",model="test")
    client.chat=Mock(return_value='{"grant":"none"}')
    history=[dict(role="user",content="This is a user talking about JSON")]
    if system:
        history.insert(0,dict(role="system",content=system))
    before=deepcopy(history)
    assert client.chat_json(history)==dict(grant="none")
    request=client.chat.call_args.args[0]
    assert request[0]["role"]=="system" and "JSON" in request[0]["content"]
    assert request[-1]==before[-1] and history==before
    assert client.chat.call_args.kwargs["response_format"]=={"type":"json_object"}
    assert client.chat.call_count==1
