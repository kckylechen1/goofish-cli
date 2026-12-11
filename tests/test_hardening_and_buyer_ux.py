"""P0 安全/并发加固与 P1 买家体验优化回归测试。"""
from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
import requests

from goofish_cli import mcp_server
from goofish_cli.commands.message.list_chats import _preview
from goofish_cli.core import (
    mtop,
    refresh,
)
from goofish_cli.core import (
    session as session_mod,
)
from goofish_cli.core import (
    token as token_mod,
)
from goofish_cli.core import (
    ws as ws_mod,
)
from goofish_cli.core.errors import GoofishError
from goofish_cli.core.item_data import normalize_item
from goofish_cli.core.message_history import parse_message, summarize_message
from goofish_cli.core.session import Session, write_cookies_json

# ── 1. MCP 工具面收敛与只读模式 ──────────────────────────────────────────


def test_mcp_default_excludes_watch_and_admin(monkeypatch):
    for var in (
        "GOOFISH_MCP_READ_ONLY",
        "GOOFISH_MCP_INCLUDE_ADMIN",
        "GOOFISH_MCP_ALLOW_TOOLS",
        "GOOFISH_MCP_EXCLUDE_TOOLS",
    ):
        monkeypatch.delenv(var, raising=False)
    names = {mcp_server._tool_name(cmd) for cmd in mcp_server._selected_commands()}
    assert "message_watch" not in names
    assert "auth_login" not in names
    assert "auth_reset_guard" not in names
    assert "skills_install" not in names
    assert {"item_get", "search_items", "message_list_chats", "message_send"} <= names


def test_mcp_read_only_hides_all_write_and_admin_tools(monkeypatch):
    monkeypatch.setenv("GOOFISH_MCP_READ_ONLY", "1")
    monkeypatch.delenv("GOOFISH_MCP_INCLUDE_ADMIN", raising=False)
    selected = mcp_server._selected_commands()
    names = {mcp_server._tool_name(cmd) for cmd in selected}
    assert all(not cmd.write for cmd in selected)
    assert "message_send" not in names
    assert "item_delete" not in names
    assert "item_publish" not in names
    assert "message_watch" not in names
    assert {"item_get", "item_view", "search_items", "message_list_chats", "auth_status"} <= names


def test_mcp_never_exposes_message_watch_even_with_allow_override(monkeypatch):
    monkeypatch.setenv("GOOFISH_MCP_INCLUDE_ADMIN", "1")
    monkeypatch.setenv("GOOFISH_MCP_ALLOW_TOOLS", "message_watch,auth_login,item_get")
    names = {mcp_server._tool_name(cmd) for cmd in mcp_server._selected_commands()}
    assert "message_watch" not in names
    assert {"auth_login", "item_get"} == names


# ── 2. MTOP 假成功与 HTTP 状态码校验 ───────────────────────────────────────


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"ret": []},
        {"ret": None},
        {"ret": "SUCCESS::str-not-list"},
        {"ret": ["SUCCESSFUL::not-exact"]},
        {"ret": ["NOT_SUCCESS::nope"]},
        {"ret": [""]},
    ],
)
def test_mtop_classify_rejects_empty_or_ambiguous_success(raw):
    with pytest.raises(GoofishError):
        mtop._classify_error(raw, "mtop.test")


def test_mtop_call_checks_http_status_before_json():
    class FakeResp:
        status_code = 502

        def json(self):
            raise AssertionError("should not parse JSON on HTTP 502")

    class FakeHttp:
        def __init__(self):
            self.cookies = requests.cookies.RequestsCookieJar()
            self.cookies.set("_m_h5_tk", "abc_123")

        def post(self, *args, **kwargs):
            return FakeResp()

    sess = Session(http=FakeHttp(), unb="u1", tracknick="", device_id="dev1")
    with pytest.raises(GoofishError, match="HTTP 502"):
        mtop.call(sess, "mtop.test", {})


def test_mtop_call_wraps_non_json_body():
    class FakeResp:
        status_code = 200

        def json(self):
            raise ValueError("not json")

    class FakeHttp:
        def __init__(self):
            self.cookies = requests.cookies.RequestsCookieJar()
            self.cookies.set("_m_h5_tk", "abc_123")

        def post(self, *args, **kwargs):
            return FakeResp()

    sess = Session(http=FakeHttp(), unb="u1", tracknick="", device_id="dev1")
    with pytest.raises(GoofishError, match="有效的 JSON"):
        mtop.call(sess, "mtop.test", {})


# ── 3. 多进程并发锁、CAS 回写与嵌套事件循环修复 ────────────────────────────


def test_refresh_does_not_clobber_concurrent_login_and_reloads_winner(tmp_path, monkeypatch):
    cookie_file = tmp_path / "cookies.json"
    monkeypatch.setenv("GOOFISH_COOKIES_PATH", str(cookie_file))
    monkeypatch.setattr(session_mod, "DEVICE_CACHE_PATH", tmp_path / "device.json")

    write_cookies_json(
        cookie_file,
        [
            {"name": "unb", "value": "u1", "domain": ".goofish.com", "path": "/"},
            {"name": "_m_h5_tk", "value": "old_1", "domain": ".goofish.com", "path": "/"},
            {"name": "cookie2", "value": "c_old", "domain": ".goofish.com", "path": "/"},
        ],
    )
    sess = Session.load(cookie_file)

    def fake_browser_run(coro):
        coro.close()
        # 模拟并发期间进程 B 写入了更新的登录态
        write_cookies_json(
            cookie_file,
            [
                {"name": "unb", "value": "u1", "domain": ".goofish.com", "path": "/"},
                {"name": "_m_h5_tk", "value": "winner_from_b_2", "domain": ".goofish.com", "path": "/"},
                {"name": "cookie2", "value": "c_winner", "domain": ".goofish.com", "path": "/"},
            ],
        )
        return [
            {"name": "unb", "value": "u1", "domain": ".goofish.com", "path": "/"},
            {"name": "_m_h5_tk", "value": "stale_from_a_1", "domain": ".goofish.com", "path": "/"},
            {"name": "cookie2", "value": "c_stale", "domain": ".goofish.com", "path": "/"},
        ]

    with patch.object(refresh, "asyncio") as mock_async:
        mock_async.run.side_effect = fake_browser_run
        ok = refresh.refresh_cookies_via_browser(sess)

    assert ok is True
    # 磁盘保留了进程 B 的胜出快照，且当前 session 已自动重载胜出快照
    reloaded = Session.load(cookie_file)
    assert reloaded.http.cookies.get("_m_h5_tk") == "winner_from_b_2"
    assert sess.http.cookies.get("_m_h5_tk") == "winner_from_b_2"


async def test_refresh_works_inside_running_event_loop(monkeypatch):
    http = requests.Session()
    http.cookies.update({"unb": "u1", "_m_h5_tk": "old_1", "cookie2": "c1"})
    sess = Session(http=http, unb="u1", tracknick="", device_id="dev1")

    async def fake_refresh_async(_inject):
        return [
            {"name": "unb", "value": "u1", "domain": ".goofish.com", "path": "/"},
            {"name": "_m_h5_tk", "value": "fresh_9", "domain": ".goofish.com", "path": "/"},
            {"name": "cookie2", "value": "c_fresh", "domain": ".goofish.com", "path": "/"},
        ]

    monkeypatch.setattr(refresh, "_refresh_async", fake_refresh_async)
    ok = refresh.refresh_cookies_via_browser(sess, persist=False)
    assert ok is True
    assert sess.http.cookies.get("_m_h5_tk") == "fresh_9"


def test_device_id_locked_concurrent_mint(tmp_path, monkeypatch):
    monkeypatch.setattr(session_mod, "DEVICE_CACHE_PATH", tmp_path / "device.json")
    mint_calls = 0

    def fake_gen(unb: str) -> str:
        nonlocal mint_calls
        mint_calls += 1
        return f"dev-{unb}-{mint_calls}"

    monkeypatch.setattr(session_mod, "generate_device_id", fake_gen)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: session_mod._load_or_mint_device_id("u99"), range(4)))

    assert len(set(results)) == 1
    assert mint_calls == 1


def test_im_token_cache_matches_device_id_and_dedupes_concurrent_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(token_mod, "TOKEN_CACHE", tmp_path / "im_token.json")
    monkeypatch.delenv("GOOFISH_IM_TOKEN", raising=False)
    calls: list[str] = []

    def fake_call(sess, *, api, data, **_kwargs):
        calls.append(data["deviceId"])
        return {"ret": ["SUCCESS::ok"], "data": {"accessToken": f"tok-{data['deviceId']}"}}

    monkeypatch.setattr(token_mod, "call", fake_call)
    s_a = Session(http=requests.Session(), unb="u1", tracknick="", device_id="dev-A")
    s_b = Session(http=requests.Session(), unb="u1", tracknick="", device_id="dev-B")

    with ThreadPoolExecutor(max_workers=4) as pool:
        res_a = list(pool.map(lambda _: token_mod.get_access_token(s_a), range(4)))
    assert res_a == ["tok-dev-A"] * 4
    assert calls == ["dev-A"]

    # 更换 device_id 不能误命中 dev-A 的缓存
    assert token_mod.get_access_token(s_b) == "tok-dev-B"
    assert calls == ["dev-A", "dev-B"]


# ── 4. /r/Conversation/listNewest 解析与 WS 复用 ──────────────────────────


def test_parse_newest_conversation_extracts_mobile_chat_and_skips_empty():
    raw_item = {
        "type": 1,
        "singleChatUserConversation": {
            "cid": "test-cid-mobile@goofish",
            "modifyTime": 1776780018537,
            "redPoint": 2,
            "lastMessage": {
                "message": {
                    "messageId": "msg-sample-1",
                    "createAt": 1776780018537,
                    "extension": {
                        "sessionType": "1",
                        "senderUserId": "test-peer-user",
                        "reminderUrl": "fleamarket://message_chat?itemId=100001&peerUserId=test-peer-user",
                    },
                }
            },
        },
    }
    parsed = ws_mod.parse_newest_conversation(raw_item)
    assert parsed is not None
    assert parsed["cid"] == "test-cid-mobile"
    assert parsed["item_id"] == "100001"
    assert parsed["unread"] == 2
    assert parsed["session_type"] == 1
    assert parsed["last_msg_ts"] == "1776780018537"
    assert "test-peer-user" in parsed["participant_user_ids"]

    # 空 cid 必须跳过
    assert ws_mod.parse_newest_conversation({"singleChatUserConversation": {"cid": ""}}) is None


async def test_collect_session_cids_queries_list_newest_on_same_ws(monkeypatch):
    sent_frames: list[dict] = []
    incoming: asyncio.Queue[str] = asyncio.Queue()

    class FakeWS:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def send(self, payload: str):
            frame = json.loads(payload)
            sent_frames.append(frame)
            lwp = frame.get("lwp")
            mid = (frame.get("headers") or {}).get("mid")
            if lwp == "/reg":
                await incoming.put(json.dumps({"code": 200, "headers": {"mid": mid}}))
                await incoming.put(json.dumps({"lwp": "/s/vulcan", "headers": {"mid": "v1"}, "body": {}}))
            elif lwp == "/r/Conversation/listNewest":
                await incoming.put(
                    json.dumps(
                        {
                            "code": 200,
                            "headers": {"mid": mid},
                            "body": [
                                {
                                    "singleChatUserConversation": {
                                        "cid": "test-cid-mobile@goofish",
                                        "modifyTime": 1776780018537,
                                        "redPoint": 1,
                                        "lastMessage": {
                                            "message": {
                                                "messageId": "msg-sample-2",
                                                "extension": {
                                                    "sessionType": "1",
                                                    "reminderUrl": "fleamarket://message_chat?itemId=100001&peerUserId=test-peer-user",
                                                },
                                            }
                                        },
                                    }
                                }
                            ],
                        }
                    )
                )

        async def recv(self):
            return await incoming.get()

    monkeypatch.setattr(ws_mod, "get_access_token", lambda _s: "tok-1")
    monkeypatch.setattr(ws_mod, "connect", lambda _s: FakeWS())
    sess = Session(http=requests.Session(), unb="test-owner", tracknick="", device_id="dev-1")

    rows = await ws_mod.collect_session_cids(sess, duration=0.25, newest_limit=10)
    assert any(f.get("lwp") == "/r/Conversation/listNewest" for f in sent_frames)
    assert len(rows) == 1
    assert rows[0]["cid"] == "test-cid-mobile"
    assert rows[0]["item_id"] == "100001"
    assert rows[0]["unread"] == 1


# ── 5. P1 买家画像 DTO 与聊天摘要可读化 ────────────────────────────────────


def test_normalize_item_buyer_radar_and_compact_flag():
    raw = {
        "ret": ["SUCCESS::调用成功"],
        "data": {
            "itemDO": {
                "itemId": "100001",
                "title": "示例路由器",
                "desc": "功能正常",
                "soldPrice": "56",
                "transportFee": "0.00",
                "wantCnt": 0,
                "browseCnt": 120,
                "imageInfos": [],
                "GMT_CREATE_DATE_KEY": "2026-04-01 12:00:00",
                "skuList": [
                    {
                        "priceInCent": 5900,
                        "quantity": 10,
                        "propertyList": [{"valueText": "配电源"}],
                    }
                ],
            },
            "sellerDO": {
                "sellerId": 100002,
                "nick": "test-seller",
                "city": "测试市",
                "itemCount": 55,
                "userRegDay": 1500,
                "zhimaLevelInfo": {"levelName": "信用极好"},
                "xianyuSummary": "百分百好评",
            },
        },
    }
    full = normalize_item(raw, "100001")
    assert "raw" in full
    assert full["seller_item_count"] == 55
    assert full["seller_reg_days"] == 1500
    assert full["seller_credit"] == "信用极好"
    assert full["seller_summary"] == "百分百好评"
    assert full["pic_count"] == 0
    assert full["want_count"] == 0
    assert full["freight"] == "0.00"
    assert full["sku_list"] == [{"label": "配电源", "price": "59", "quantity": 10}]

    compact = normalize_item(raw, "100001", compact=True)
    assert "raw" not in compact
    assert compact["seller_item_count"] == 55
    assert compact["sku_list"] == full["sku_list"]


def test_parse_message_adds_readable_time_card_and_image_summary():
    trade_model = {
        "message": {
            "cid": "test-cid@goofish",
            "messageId": "msg-card-1",
            "createAt": 1776780018537,
            "sender": {"uid": "test-buyer"},
            "receivers": [{"uid": "test-seller"}],
            "extension": {"sessionType": "1", "senderUserId": "test-buyer", "reminderTitle": "买家"},
            "content": {
                "contentType": 26,
                "dxCard": {
                    "item": {"main": {"exContent": {"title": "我已付款，等待你发货"}}}
                },
            },
        }
    }
    parsed_card = parse_message(trade_model, "test-cid")
    assert parsed_card["created_at"] == 1776780018537
    assert parsed_card["created_at_iso"] == "2026-04-21T22:00:18+08:00"
    assert parsed_card["msg_kind"] == "trade_card"
    assert parsed_card["summary"] == "我已付款，等待你发货"
    assert _preview(parsed_card["message"]) == "我已付款，等待你发货"

    img_payload = {
        "contentType": 2,
        "image": {"pics": [{"url": "https://img.example/a.jpg"}, {"url": "https://img.example/b.jpg"}]},
    }
    kind, summary, urls = summarize_message(img_payload)
    assert kind == "image"
    assert summary == "[图片×2]"
    assert urls == ["https://img.example/a.jpg", "https://img.example/b.jpg"]
