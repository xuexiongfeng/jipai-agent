import streamlit as st
import requests
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

API_KEY = st.secrets["DEEPSEEK_API_KEY"]

PRICES = {"大头贴机": 16800, "一体机": 23800, "贴纸机": 16800}

CHUNKS = [
    "吉拍公司介绍：吉拍是写真亭机器工厂，卖机器给想开店的 B 端客户，不直接对消费者营业。",
    "大头贴机：16800 元一台，适合商场、步行街，拍照打印一体。",
    "一体机：23800 元一台，功能最全，适合客流大的场地。",
    "贴纸机：16800 元一台，可以做贴纸，年轻人喜欢，适合文创店和商场。",
    "开店支持：买机器帮客户落地开店，一般 15 天内能开起来，包括选址建议、安装、培训。",
    "售后保修：机器保修 1 年，保修期内免费维修，超过保修期收费维修。",
    "付款方式：支持对公转账，分期需要和业务同事单独谈，代码里没有写就不承诺。",
]

def ask_ai(system_text, user_text):
    url = "https://api.deepseek.com/chat/completions"
    headers = {"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"}
    data = {"model": "deepseek-chat", "messages": [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]}
    resp = requests.post(url, headers=headers, json=data, timeout=60)
    reply = resp.json()["choices"][0]["message"]["content"]
    reply = reply.replace("```json", "").replace("```", "").strip()
    return json.loads(reply)

def search_kb(question):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
    chunk_vectors = vectorizer.fit_transform(CHUNKS)
    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, chunk_vectors)[0]
    ranked = sorted(zip(scores, CHUNKS), reverse=True)
    found = [chunk for score, chunk in ranked if score > 0.05][:3]
    if not found:
        return "知识库里没找到"
    return "知识库找到：" + "；".join(found)

st.title("吉拍 AI 业务助手")
message = st.text_input("客户说什么（比如：机器坏了怎么办，贴纸机多少钱，电话 13800000000）：")

if st.button("发送"):
    history = ""
    for step in range(1, 5):
        decision = ask_ai(
            "你是一个写真亭工厂的业务客服，你能用三个工具：查价格（参数是机器名，只能是大头贴机、一体机、贴纸机）、记线索（参数是客户留下的联系方式）、查知识库（参数是客户的问题，比如保修、开店、付款这类）。看客户的话和已经做完的事，决定下一步。还没做完就调用下一个工具；都做完了就选结束。不要重复已经做完的工具。只返回 JSON，格式：{\"tool\": \"查价格\", \"arg\": \"贴纸机\"} 或者 {\"tool\": \"记线索\", \"arg\": \"13800000000\"} 或者 {\"tool\": \"查知识库\", \"arg\": \"机器坏了怎么办\"} 或者 {\"tool\": \"结束\", \"arg\": \"\"}",
            "客户说：" + message + "\n已经做完：" + (history if history else "还没有"),
        )
        st.write("第", step, "轮 AI 决定：", decision["tool"], decision["arg"])
        if decision["tool"] == "结束":
            break
        elif decision["tool"] == "查价格":
            price = PRICES.get(decision["arg"], "没查到")
            tool_result = decision["arg"] + "的价格是 " + str(price) + " 元一台"
        elif decision["tool"] == "记线索":
            with open("leads.txt", "a", encoding="utf-8") as f:
                f.write("线索：" + decision["arg"] + "，原话：" + message + "\n")
            tool_result = "线索已保存：" + decision["arg"]
        elif decision["tool"] == "查知识库":
            tool_result = search_kb(decision["arg"])
        else:
            tool_result = "不认识的工具：" + decision["tool"]
        st.write("工具执行结果：", tool_result)
        history = history + tool_result + "；"
    final = ask_ai(
        "你是一个写真亭工厂的业务客服。按下面已经做完的事，给客户回一段话，专业亲切，不超过 120 个字。知识里没有的不要编。只返回 JSON，格式：{\"answer\": \"回答\"}",
        "客户说：" + message + "\n已经做完：" + history,
    )
    st.write("—— 最终回答 ——")
    st.success(final["answer"])