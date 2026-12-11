import hashlib
import json
import time
import os

import streamlit as st
from openai import OpenAI

import conversation_store as conv
import prompt_store

# ================= 页面设置 =================
st.set_page_config(page_title="AI 对话助手", page_icon="💬", layout="wide")

# ================= 深度美化 CSS =================
st.markdown("""
<style>
    /* 1. 隐藏顶部红色彩带、菜单、底部水印 */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* 2. 整体背景改为极简白 */
    .stApp { background-color: #ffffff; }
    
    /* 3. 侧边栏美化（浅灰背景，去掉生硬的线条） */
    [data-testid="stSidebar"] {
        background-color: #f9f9f9;
        border-right: none;
    }
    
    /* 4. 聊天气泡美化：圆角、去黑边、加极淡阴影 */
    [data-testid="stChatMessage"] {
        background-color: transparent;
        padding: 10px 0;
        box-shadow: none;
        border: none;
    }
    
    /* 5. 用户发送的气泡（浅蓝色） */
    [data-testid="stChatMessage"]:nth-child(even) {
        background-color: #f4f8ff;
        border-radius: 16px;
        padding: 16px;
        margin-bottom: 20px;
    }
    
    /* 6. 输入框美化（圆角胶囊状） */
    [data-testid="stChatInput"] {
        border-radius: 24px;
        border: 1px solid #e5e7eb;
        background-color: #f4f4f4;
        padding: 10px;
    }
    [data-testid="stChatInput"] textarea {
        color: #1f2937;
    }
    
    /* 7. 模型选择下拉框美化 */
    [data-baseweb="select"] > div {
        border-radius: 8px;
        border-color: #e5e7eb;
    }
    
    /* 8. 按钮美化（蓝色主色调） */
    .stButton>button {
        border-radius: 8px;
        border: 1px solid #e5e7eb;
        color: #374151;
        transition: all 0.2s;
    }
    .stButton>button:hover {
        border-color: #4d6bfe;
        color: #4d6bfe;
    }
    
    /* 9. 标题字体 */
    h1 { font-size: 1.8rem !important; font-weight: 600 !important; color: #1f2937; }
    .stCaption { color: #6b7280; }
</style>
""", unsafe_allow_html=True)

# ================= 初始化 =================
st.title("💬 AI 对话助手")
st.caption("DeepSeek 流式对话 · Prompt 模板 · 对话分支 · 思维链")

prompt_store.init_db()
conv.init_db()

_api_key = None
try:
    _api_key = st.secrets.get("DEEPSEEK_API_KEY")
except Exception:
    pass
if not _api_key:
    _api_key = os.environ.get("DEEPSEEK_API_KEY")
if not _api_key:
    _f = os.environ.get("DEEPSEEK_API_KEY_FILE")
    if _f and os.path.exists(_f):
        _api_key = open(_f).read().strip()
if not _api_key:
    st.error("未配置 DEEPSEEK_API_KEY。")
    st.stop()

client = OpenAI(api_key=_api_key, base_url="https://api.deepseek.com")

if "current_conv_id" not in st.session_state:
    convs = conv.list_conversations()
    st.session_state.current_conv_id = convs[0]["id"] if convs else conv.create_conversation("新对话")
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "last_error" not in st.session_state:
    st.session_state.last_error = None
if "current_prompt_id" not in st.session_state:
    st.session_state.current_prompt_id = None
if "prompt_edit_mode" not in st.session_state:
    st.session_state.prompt_edit_mode = None
if "compare_conv_id" not in st.session_state:
    st.session_state.compare_conv_id = None


def current_conv():
    return conv.get_conversation(st.session_state.current_conv_id)


def current_messages():
    return conv.list_messages(st.session_state.current_conv_id)


def _render_prompt_editor(edit: dict, prompt_by_id: dict) -> None:
    is_create = edit["mode"] == "create"
    src = None if is_create else prompt_by_id.get(edit.get("id"))
    if not is_create and src is None:
        st.error("模板不存在或已被删除。")
        st.session_state.prompt_edit_mode = None
        return
    token = edit["token"]
    fk = f"prompt_form_{token}"
    st.session_state.setdefault(fk + "_name", "" if src is None else src["name"])
    st.session_state.setdefault(fk + "_sys", "" if src is None else (src["system_prompt"] or ""))
    if fk + "_prefill_rows" not in st.session_state:
        st.session_state[fk + "_prefill_rows"] = [] if src is None else prompt_store.prefill_to_editor_rows(src)
    st.divider()
    st.subheader("➕ 新建模板" if is_create else f"✏️ 编辑：{src['name']}")
    name = st.text_input("模板名称", key=fk + "_name")
    system_prompt = st.text_area("System Prompt", height=100, key=fk + "_sys")
    st.markdown("**前置消息**")
    rows = st.session_state[fk + "_prefill_rows"]
    to_delete = None
    for i, row in enumerate(rows):
        c_role, c_content, c_del = st.columns([1, 5, 0.6])
        with c_role:
            st.selectbox("role", ["user", "assistant"],
                         index=0 if row["role"] == "user" else 1,
                         key=fk + f"_role_{i}", label_visibility="collapsed")
        with c_content:
            st.text_area("content", value=row["content"], key=fk + f"_content_{i}",
                         label_visibility="collapsed", height=68)
        with c_del:
            if st.button("🗑️", key=fk + f"_del_{i}", use_container_width=True):
                to_delete = i
    if to_delete is not None:
        st.session_state[fk + "_prefill_rows"].pop(to_delete)
        st.rerun()
    if st.button("➕ 添加一条前置消息", key=fk + "_add"):
        st.session_state[fk + "_prefill_rows"].append({"role": "user", "content": ""})
        st.rerun()
    col_save, col_cancel = st.columns(2)
    save = col_save.button("💾 保存", type="primary", use_container_width=True, key=fk + "_save")
    cancel = col_cancel.button("取消", use_container_width=True, key=fk + "_cancel")
    if cancel:
        st.session_state.prompt_edit_mode = None
        for k in list(st.session_state.keys()):
            if k.startswith(fk + "_"):
                del st.session_state[k]
        st.rerun()
    if save:
        live_rows = []
        for i in range(len(rows)):
            live_rows.append({
                "role": st.session_state.get(fk + f"_role_{i}", rows[i]["role"]),
                "content": st.session_state.get(fk + f"_content_{i}", rows[i]["content"]),
            })
        try:
            if is_create:
                new_id = prompt_store.create_prompt(name, system_prompt, live_rows)
                st.session_state.current_prompt_id = new_id
            else:
                prompt_store.update_prompt(src["id"], name, system_prompt, live_rows)
                st.session_state.current_prompt_id = src["id"]
            st.session_state.prompt_edit_mode = None
            for k in list(st.session_state.keys()):
                if k.startswith(fk + "_"):
                    del st.session_state[k]
            st.rerun()
        except ValueError as e:
            st.error(str(e))
    if not is_create and src:
        with st.expander("⚠️ 危险操作"):
            confirm = st.checkbox(f"确认删除「{src['name']}」", key=fk + "_del_confirm")
            if st.button("🗑️ 永久删除", disabled=not confirm,
                         use_container_width=True, key=fk + "_del_btn"):
                prompt_store.delete_prompt(src["id"])
                remaining = prompt_store.list_prompts()
                st.session_state.current_prompt_id = remaining[0]["id"] if remaining else None
                st.session_state.prompt_edit_mode = None
                st.rerun()


with st.sidebar:
    st.header("⚙️ 参数设置")
    model_choice = st.selectbox("模型版本", ["deepseek-v4-pro", "deepseek-flash"])
    temp = 1.0
    if model_choice == "deepseek-flash":
        temp = st.slider("Temperature", 0.0, 1.5, 1.0, 0.1)
    else:
        st.info("💡 V4-Pro 模式锁定 Temperature。")

    st.header("📝 Prompt 模板")
    prompts = prompt_store.list_prompts()
    prompt_ids = [p["id"] for p in prompts]
    prompt_by_id = {p["id"]: p for p in prompts}
    cur_conv = current_conv()
    bound_pid = cur_conv.get("prompt_id") if cur_conv else None
    if bound_pid not in prompt_ids:
        if st.session_state.current_prompt_id not in prompt_ids:
            st.session_state.current_prompt_id = prompt_ids[0] if prompt_ids else None
    else:
        st.session_state.current_prompt_id = bound_pid

    if prompts:
        idx = prompt_ids.index(st.session_state.current_prompt_id)
        selected_id = st.selectbox("当前模板", options=prompt_ids,
                                   format_func=lambda x: prompt_by_id[x]["name"], index=idx)
        if selected_id != st.session_state.current_prompt_id:
            st.session_state.current_prompt_id = selected_id
            if cur_conv:
                conv.update_conversation_prompt(cur_conv["id"], selected_id)
            st.rerun()
        cur_prompt = prompt_by_id[selected_id]
        with st.expander("🔍 预览当前模板", expanded=False):
            sp = (cur_prompt.get("system_prompt") or "").strip()
            prefill = prompt_store.prefill_messages(cur_prompt)
            if sp:
                st.markdown("**System**")
                st.code(sp, language="text")
            else:
                st.caption("_（无 System Prompt）_")
            if prefill:
                st.markdown(f"**前置消息（{len(prefill)} 条）**")
                for i, m in enumerate(prefill, 1):
                    st.markdown(f"`{i}. {m['role']}`")
                    st.code(m["content"], language="text")
            else:
                st.caption("_（无前置消息）_")
        c1, c2, c3 = st.columns(3)
        if c1.button("➕ 新建", use_container_width=True):
            st.session_state.prompt_edit_mode = {"mode": "create", "token": time.time_ns()}
            st.rerun()
        if c2.button("✏️ 编辑", use_container_width=True):
            st.session_state.prompt_edit_mode = {"mode": "edit", "id": selected_id, "token": time.time_ns()}
            st.rerun()
        if c3.button("📋 复制", use_container_width=True):
            try:
                new_id = prompt_store.duplicate_prompt(selected_id)
                st.session_state.current_prompt_id = new_id
                if cur_conv:
                    conv.update_conversation_prompt(cur_conv["id"], new_id)
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    else:
        cur_prompt = None
        st.info("还没有模板。")
        if st.button("➕ 新建模板", use_container_width=True):
            st.session_state.prompt_edit_mode = {"mode": "create", "token": time.time_ns()}
            st.rerun()

    if st.session_state.prompt_edit_mode:
        _render_prompt_editor(st.session_state.prompt_edit_mode, prompt_by_id)

    st.divider()
    st.header("🌿 对话分支")
    all_convs = conv.list_conversations()
    conv_ids = [c["id"] for c in all_convs]
    conv_by_id = {c["id"]: c for c in all_convs}
    if st.session_state.current_conv_id not in conv_ids:
        st.session_state.current_conv_id = conv_ids[0] if conv_ids else conv.create_conversation("新对话")
        st.rerun()

    def _conv_label(cid):
        c = conv_by_id[cid]
        mark = "🌿 " if c.get("parent_id") else ""
        return f"{mark}{c.get('title') or ('对话 ' + str(cid))}"

    cidx = conv_ids.index(st.session_state.current_conv_id)
    picked = st.selectbox("当前对话", options=conv_ids, format_func=_conv_label, index=cidx)
    if picked != st.session_state.current_conv_id:
        st.session_state.current_conv_id = picked
        st.session_state.compare_conv_id = None
        st.rerun()

    cur = current_conv()
    msgs = current_messages()

    with st.expander("🌿 新建分支 / 对比", expanded=False):
        if msgs:
            fork_choices = [m["id"] for m in msgs]
            fork_labels = {m["id"]: f"#{m['id']} {m['role']} · {(m['content'] or '')[:40]}" for m in msgs}
            fork_at = st.selectbox("fork 点（含此消息）", fork_choices,
                                   format_func=lambda x: fork_labels[x], index=len(fork_choices) - 1)
        else:
            fork_at = None
            st.caption("当前对话为空，fork 将创建一个空分支。")
        inherit_prompt = st.checkbox("新分支沿用当前模板", value=True)
        branch_prompt = cur.get("prompt_id") if inherit_prompt else st.session_state.current_prompt_id
        if st.button("🌿 Fork 新分支", use_container_width=True):
            try:
                new_id = conv.fork_conversation(st.session_state.current_conv_id,
                                                fork_point_message_id=fork_at, prompt_id=branch_prompt)
                st.session_state.current_conv_id = new_id
                st.rerun()
            except ValueError as e:
                st.error(str(e))
        st.divider()
        compare_ids = [cid for cid in conv_ids if cid != st.session_state.current_conv_id]
        if compare_ids:
            cmp = st.selectbox("对比另一分支", options=[None] + compare_ids,
                               format_func=lambda x: "（不对比）" if x is None else _conv_label(x),
                               key="cmp_select")
            if cmp != st.session_state.compare_conv_id:
                st.session_state.compare_conv_id = cmp
                st.rerun()

    if st.button("🗑️ 删除当前对话及其子分支", use_container_width=True):
        conv.delete_conversation(st.session_state.current_conv_id)
        remaining = conv.list_conversations()
        st.session_state.current_conv_id = remaining[0]["id"] if remaining else conv.create_conversation("新对话")
        st.session_state.compare_conv_id = None
        st.rerun()


def _render_message_list(message_list, key_prefix=""):
    for msg in message_list:
        with st.chat_message(msg["role"]):
            if msg.get("reasoning_content"):
                with st.expander("🧠 思维链 (Reasoning)"):
                    st.markdown(msg["reasoning_content"])
            content = msg.get("content", "")
            if content:
                st.markdown(content)
            elif msg["role"] == "assistant":
                st.markdown("_（仅返回思维链，无正文）_")


if st.session_state.compare_conv_id:
    left_id = st.session_state.current_conv_id
    right_id = st.session_state.compare_conv_id
    c_left, c_right = st.columns(2)
    with c_left:
        st.caption(f"**{_conv_label(left_id)}**")
        _render_message_list(conv.list_messages(left_id), "L")
    with c_right:
        st.caption(f"**{_conv_label(right_id)}**")
        _render_message_list(conv.list_messages(right_id), "R")
    st.info("对比模式下输入框不可用。")
    input_disabled = True
else:
    _render_message_list(current_messages())
    input_disabled = False

if st.session_state.last_error:
    st.error(f"⚠️ 上次请求异常：{st.session_state.last_error}")
    def _drop_partial_assistant():
        last = conv.last_message(st.session_state.current_conv_id)
        if last and last["role"] == "assistant":
            conv.pop_last_message(st.session_state.current_conv_id, "assistant")
    c_retry, c_discard = st.columns(2)
    if c_retry.button("🔄 重试", use_container_width=True):
        _drop_partial_assistant()
        last = conv.last_message(st.session_state.current_conv_id)
        if last and last["role"] == "user":
            st.session_state.pending_prompt = last["content"]
        st.session_state.last_error = None
        st.rerun()
    if c_discard.button("🗑️ 丢弃上一条", use_container_width=True):
        _drop_partial_assistant()
        conv.pop_last_message(st.session_state.current_conv_id, "user")
        st.session_state.last_error = None
        st.rerun()
    st.info("⬆️ 先处理错误再发送新消息。")
    input_disabled = True
elif (current_messages() and current_messages()[-1]["role"] == "user"
      and not st.session_state.pending_prompt and not st.session_state.last_error):
    st.warning("⚠️ 上一条请求被中断，未收到回复。")
    c_retry, c_discard = st.columns(2)
    if c_retry.button("🔄 重新生成", use_container_width=True):
        st.session_state.pending_prompt = current_messages()[-1]["content"]
        st.rerun()
    if c_discard.button("🗑️ 丢弃上一条", use_container_width=True):
        conv.pop_last_message(st.session_state.current_conv_id, "user")
        st.rerun()
    input_disabled = True

can_input = (not input_disabled and not st.session_state.last_error
             and not st.session_state.pending_prompt
             and (not current_messages() or current_messages()[-1]["role"] == "assistant"))

if prompt := st.chat_input("输入消息...", disabled=not can_input):
    conv.append_message(st.session_state.current_conv_id, "user", prompt)
    if not (current_conv().get("title") or "").strip():
        conv.rename_conversation(st.session_state.current_conv_id, prompt[:30])
    st.session_state.pending_prompt = prompt
    st.session_state.last_error = None
    st.rerun()

if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None
    cid = st.session_state.current_conv_id
    conv_obj = current_conv()
    used_prompt_id = conv_obj.get("prompt_id") if conv_obj else None
    if used_prompt_id not in prompt_by_id:
        used_prompt_id = st.session_state.current_prompt_id
    used_prompt = prompt_by_id.get(used_prompt_id) if used_prompt_id else None
    with st.chat_message("assistant"):
        hint = st.empty()
        reasoning_box = st.empty()
        ph = st.empty()
        rph = None
        full_response = ""
        reasoning = ""
        history = conv.list_messages(cid)
        raw_history = history[-40:]
        req_messages = [{"role": m["role"], "content": m["content"]} for m in raw_history]
        while req_messages and req_messages[0]["role"] != "user":
            req_messages = req_messages[1:]
        prefix = []
        if used_prompt:
            sp = (used_prompt.get("system_prompt") or "").strip()
            if sp:
                prefix.append({"role": "system", "content": sp})
            prefix.extend(prompt_store.prefill_messages(used_prompt))
        req_messages = prefix + req_messages
        prompt_snapshot = {
            "prompt_id": used_prompt_id,
            "template_name": used_prompt["name"] if used_prompt else None,
            "system_prompt": (used_prompt.get("system_prompt") or "") if used_prompt else "",
            "prefill_messages": prompt_store.prefill_messages(used_prompt),
        }
        try:
            hint.info("⚡ 生成中...")
            kwargs = {"model": model_choice, "messages": req_messages, "stream": True}
            if model_choice == "deepseek-flash":
                kwargs["temperature"] = temp
            stream = client.chat.completions.create(**kwargs)
            first_chunk = True
            last_render = 0.0
            last_reasoning_render = 0.0
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                finish = chunk.choices[0].finish_reason
                if first_chunk:
                    hint.empty()
                    first_chunk = False
                if getattr(delta, "reasoning_content", None):
                    if rph is None:
                        rph = reasoning_box.expander("🧠 思维链 (Reasoning)", expanded=True).empty()
                    reasoning += delta.reasoning_content
                    now = time.time()
                    if now - last_reasoning_render > 0.05 or finish:
                        rph.markdown(reasoning)
                        last_reasoning_render = now
                if delta and delta.content:
                    full_response += delta.content
                    now = time.time()
                    if now - last_render > 0.05 or finish:
                        ph.markdown(full_response + "▌")
                        last_render = now
            hint.empty()
            if rph is not None:
                rph.markdown(reasoning)
            else:
                reasoning_box.empty()
            if not full_response.strip() and not reasoning.strip():
                raise ValueError("模型返回空响应")
            if full_response.strip():
                ph.markdown(full_response)
            else:
                ph.markdown("_（仅返回思维链，无正文）_")
            conv.append_message(cid, "assistant", content=full_response,
                                reasoning_content=reasoning,
                                meta={"model": model_choice, "prompt_snapshot": prompt_snapshot})
        except Exception as e:
            hint.empty()
            ph.empty()
            reasoning_box.empty()
            st.session_state.last_error = str(e)
            if full_response:
                conv.append_message(cid, "assistant", content=full_response,
                                    reasoning_content=reasoning,
                                    meta={"model": model_choice, "partial": True,
                                          "prompt_snapshot": prompt_snapshot})
            st.rerun()
        st.rerun()

st.sidebar.divider()
st.sidebar.header("📝 对话导出")

def _msgs_sig(message_list):
    if not message_list:
        return (0,)
    last = message_list[-1]
    return (len(message_list), last.get("role"),
            hashlib.md5((last.get("content") or "").encode()).hexdigest(),
            hashlib.md5((last.get("reasoning_content") or "").encode()).hexdigest())

export_conv = current_conv()
export_msgs = current_messages()
export_sig = (_msgs_sig(export_msgs), model_choice, temp, st.session_state.current_conv_id)

if st.session_state.get("_export_sig") != export_sig or "_export_json" not in st.session_state:
    st.session_state._export_sig = export_sig
    st.session_state._export_json = json.dumps({
        "conversation": {
            "id": export_conv["id"] if export_conv else None,
            "title": export_conv.get("title") if export_conv else None,
            "parent_id": export_conv.get("parent_id") if export_conv else None,
            "fork_point_message_id": export_conv.get("fork_point_message_id") if export_conv else None,
            "prompt_id": export_conv.get("prompt_id") if export_conv else None,
        },
        "model": model_choice,
        "temperature": temp if model_choice == "deepseek-flash" else "N/A",
        "messages": export_msgs,
    }, ensure_ascii=False, indent=2, default=str)

st.sidebar.download_button("📥 下载当前对话 (JSON)",
                           data=st.session_state._export_json,
                           file_name=f"conversation_{st.session_state.current_conv_id}.json",
                           mime="application/json", use_container_width=True)
