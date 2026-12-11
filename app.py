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

# ================= 终极去英文/去丑 CSS =================
st.markdown("""
<style>
    /* 1. 彻底隐藏页面上的所有英文菜单、分享按钮、黑框按钮 */
    #MainMenu {visibility: hidden !important;}
    header {visibility: hidden !important; display: none !important;}
    footer {visibility: hidden !important;}
    [data-testid="stToolbar"] {visibility: hidden !important; display: none !important;}
    [data-testid="stDecoration"] {visibility: hidden !important; display: none !important;}
    [data-testid="manage-app-button"] {display: none !important;}
    .stDeployButton {display: none !important;}
    
    /* 2. 隐藏右下角的英文 Manage app 按钮 */
    iframe[title="streamlit_app"] { display: none; }
    
    /* 3. 背景纯白，干掉所有多余边框 */
    .stApp { background-color: #ffffff; }
    [data-testid="stSidebar"] { background-color: #f9f9f9; }
    
    /* 4. 极简聊天气泡 */
    [data-testid="stChatMessage"] {
        background-color: transparent;
        padding: 10px 0;
        box-shadow: none;
        border: none;
    }
    
    /* 5. 输入框改成圆角大胶囊 */
    [data-testid="stChatInput"] {
        border-radius: 24px;
        border: 1px solid #e5e7eb;
        background-color: #f4f4f4;
        padding: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    
    /* 6. 隐藏所有代码块的黑框/报错框 */
    .stAlert { display: none !important; }
    [data-testid="stException"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ================= 核心逻辑 =================
st.title("💬 AI 对话助手")
st.caption("DeepSeek 对话 · 模板切换")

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

def current_conv():
    return conv.get_conversation(st.session_state.current_conv_id)

def current_messages():
    return conv.list_messages(st.session_state.current_conv_id)

with st.sidebar:
    st.header("⚙️ 参数设置")
    model_choice = st.selectbox("模型版本", ["deepseek-v4-pro", "deepseek-flash"])
    temp = 1.0
    if model_choice == "deepseek-flash":
        temp = st.slider("Temperature", 0.0, 1.5, 1.0, 0.1)
    else:
        st.info("💡 V4-Pro 模式锁定。")

    st.header("📝 人设模板")
    prompts = prompt_store.list_prompts()
    prompt_ids = [p["id"] for p in prompts]
    prompt_by_id = {p["id"]: p for p in prompts}
    
    if prompts:
        if st.session_state.current_prompt_id not in prompt_ids:
            st.session_state.current_prompt_id = prompt_ids[0]
        idx = prompt_ids.index(st.session_state.current_prompt_id)
        selected_id = st.selectbox("当前模板", options=prompt_ids,
                                   format_func=lambda x: prompt_by_id[x]["name"], index=idx)
        st.session_state.current_prompt_id = selected_id
        cur_prompt = prompt_by_id[selected_id]

    st.divider()
    st.header("🌿 对话记录")
    all_convs = conv.list_conversations()
    conv_ids = [c["id"] for c in all_convs]
    conv_by_id = {c["id"]: c for c in all_convs}

    def _conv_label(cid):
        c = conv_by_id[cid]
        return c.get('title') or f"对话 {cid}"

    cidx = conv_ids.index(st.session_state.current_conv_id) if st.session_state.current_conv_id in conv_ids else 0
    picked = st.selectbox("历史对话", options=conv_ids, format_func=_conv_label, index=cidx)
    if picked != st.session_state.current_conv_id:
        st.session_state.current_conv_id = picked
        st.rerun()

# 主界面
for msg in current_messages():
    with st.chat_message(msg["role"]):
        if msg.get("reasoning_content"):
            with st.expander("🧠 思考过程"):
                st.markdown(msg["reasoning_content"])
        if msg.get("content"):
            st.markdown(msg["content"])

# 输入框
can_input = not st.session_state.last_error and not st.session_state.pending_prompt
if prompt := st.chat_input("输入消息...", disabled=not can_input):
    conv.append_message(st.session_state.current_conv_id, "user", prompt)
    st.session_state.pending_prompt = prompt
    st.session_state.last_error = None
    st.rerun()

if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None
    cid = st.session_state.current_conv_id
    conv_obj = current_conv()
    used_prompt_id = conv_obj.get("prompt_id") if conv_obj else st.session_state.current_prompt_id
    used_prompt = prompt_by_id.get(used_prompt_id)

    with st.chat_message("assistant"):
        hint = st.empty()
        reasoning_box = st.empty()
        ph = st.empty()
        rph = None
        full_response = ""
        reasoning = ""

        history = conv.list_messages(cid)[-40:]
        req_messages = [{"role": m["role"], "content": m["content"]} for m in history]
        prefix = []
        if used_prompt:
            if used_prompt.get("system_prompt"):
                prefix.append({"role": "system", "content": used_prompt["system_prompt"]})
            prefix.extend(prompt_store.prefill_messages(used_prompt))
        req_messages = prefix + req_messages

        try:
            hint.info("生成中...")
            kwargs = {"model": model_choice, "messages": req_messages, "stream": True}
            if model_choice == "deepseek-flash":
                kwargs["temperature"] = temp
            stream = client.chat.completions.create(**kwargs)

            first_chunk = True
            last_render = 0
            last_reasoning_render = 0

            for chunk in stream:
                if not chunk.choices: continue
                delta = chunk.choices[0].delta
                finish = chunk.choices[0].finish_reason
                if first_chunk:
                    hint.empty()
                    first_chunk = False
                if getattr(delta, "reasoning_content", None):
                    if rph is None:
                        rph = reasoning_box.expander("🧠 思考过程", expanded=True).empty()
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
            if rph: rph.markdown(reasoning)
            if not full_response.strip() and not reasoning.strip():
                raise ValueError("无响应")
            ph.markdown(full_response if full_response.strip() else "_（仅思考）_")
            
            conv.append_message(cid, "assistant", content=full_response, reasoning_content=reasoning,
                                meta={"model": model_choice})
        except Exception as e:
            hint.empty()
            ph.empty()
            st.session_state.last_error = str(e)
            st.rerun()
        st.rerun()
