import os
import shutil
import re
import time
from urllib.parse import quote, unquote
from flask import Flask, request, Response
from twilio.twiml.voice_response import VoiceResponse, Gather
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

app = Flask(__name__)

# --- 설정 구간 ---
KNOWLEDGE_DIR = "./knowledge"
DB_DIR = "./chroma_db_local"
MODEL_NAME = "qwen3:1.7b" 
BASE_URL = "http://localhost:11435"

# [속도 및 완성도 튜닝] num_predict를 300으로 늘려 문장이 잘리지 않게 합니다.
llm = OllamaLLM(
    model=MODEL_NAME, 
    base_url=BASE_URL, 
    temperature=0.3, 
    num_predict=300, 
    top_p=0.9
)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# [보정] 음성 인식 오류 매핑 (신수원, 신현준 -> 시앤지원)
PHONETIC_CORRECTIONS = {
    "신수원": "시앤지원",
    "신수원": "시앤지원",
    "신현준": "시앤지원",
    "신지원": "시앤지원",
    "신지언": "시앤지원",
    "현재": "한전",
    "한전에": "한전 KNF 원자력연료",
}

def initialize_vector_db():
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
    if not os.path.exists(KNOWLEDGE_DIR):
        os.makedirs(KNOWLEDGE_DIR)
        return None
    all_docs = []
    for filename in os.listdir(KNOWLEDGE_DIR):
        if filename.endswith(".txt"):
            path = os.path.join(KNOWLEDGE_DIR, filename)
            for enc in ['utf-8', 'cp949']:
                try:
                    loader = TextLoader(path, encoding=enc)
                    all_docs.extend(loader.load())
                    print(f"로그: 파일 로드 성공 - {filename}")
                    break
                except: continue
    if not all_docs: return None
    # 검색 정확도를 위해 조각 크기 조정
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    docs = text_splitter.split_documents(all_docs)
    return Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory=DB_DIR)

vectorstore = initialize_vector_db()

def clean_for_speech(text):
    if not text: return ""
    # 마크다운 및 특수문자 제거
    cleaned = re.sub(r'[#\*_\-`>]', '', text)
    cleaned = cleaned.replace('&', ' 그리고 ').replace('<', ' ').replace('>', ' ')
    cleaned = cleaned.replace('\n', ' ').strip()
    return cleaned

@app.route("/voice", methods=['GET', 'POST'])
def voice():
    response = VoiceResponse()
    gather = Gather(
        input='speech', 
        action='/wait', 
        language='ko-KR', 
        timeout='10', # 여유 있게 10초 대기
        speechTimeout='auto',
        actionOnEmptyResult='true'
    )
    gather.say("말씀해 주세요. 무엇을 도와드릴까요?", voice='Polly.Seoyeon', language='ko-KR')
    response.append(gather)
    return Response(str(response), mimetype='text/xml')

@app.route("/wait", methods=['GET', 'POST'])
def wait():
    user_speech = request.values.get('SpeechResult', '')
    response = VoiceResponse()

    if not user_speech:
        response.say("말씀이 없으셔서 통화를 종료합니다.", voice='Polly.Seoyeon', language='ko-KR')
        response.hangup()
    else:
        # 인식 보정 로직
        corrected_speech = user_speech
        for wrong, right in PHONETIC_CORRECTIONS.items():
            corrected_speech = corrected_speech.replace(wrong, right)
        
        print(f"로그: 인식 원문({user_speech}) -> 보정본({corrected_speech})")
        
        response.say("정보를 확인 중입니다. 잠시만 기다려 주세요.", voice='Polly.Seoyeon', language='ko-KR')
        encoded_speech = quote(corrected_speech)
        # 보정된 텍스트를 넘김
        response.redirect(f'/respond?SpeechResult={encoded_speech}')
    
    return Response(str(response), mimetype='text/xml')

@app.route("/respond", methods=['GET', 'POST'])
def respond():
    start_time = time.time()
    user_speech = unquote(request.values.get('SpeechResult', ''))
    response = VoiceResponse()

    print(f"로그: AI 연산 시작 (질문: {user_speech})")
    
    try:
        context = ""
        if vectorstore:
            # k=10으로 늘려 더 풍부한 정보를 찾음
            docs = vectorstore.similarity_search(user_speech, k=10)
            context = "\n".join([d.page_content for d in docs])

        # AI가 빈 대답을 하지 않도록 페르소나 강화
        prompt = f"""너는 회사의 전문 상담원이야. 아래 [지식 정보]를 바탕으로 질문에 답해줘.
        만약 정보가 있다면 2문장 정도로 명확하게 대답하고, 정보가 없다면 "죄송합니다. 해당 내용은 문서에서 찾을 수 없습니다."라고 대답해.
        절대 빈 문장을 출력하지 마.
        
        [지식 정보]:
        {context}
        
        [질문]: {user_speech}"""

        raw_answer = llm.invoke(prompt)
        ai_answer = clean_for_speech(raw_answer)
        
        # [예외 처리] 만약 AI 답변이 비어있다면 기본 응답 제공
        if not ai_answer or len(ai_answer) < 5:
            ai_answer = "죄송합니다. 관련 정보를 찾는 데 시간이 오래 걸리거나 내용을 찾지 못했습니다. 다시 한번 말씀해 주시겠어요?"

        print(f"AI 실제 답변 내용: {ai_answer}")
        print(f"소요시간: {time.time() - start_time:.2f}초")

        # 답변 출력
        response.pause(length=1)
        response.say(ai_answer, voice='Polly.Seoyeon', language='ko-KR')
        response.pause(length=1)
        response.say("더 궁금하신 점이 있나요?", voice='Polly.Seoyeon', language='ko-KR')
        response.redirect('/voice')
        
    except Exception as e:
        print(f"에러 발생: {e}")
        response.say("오류가 발생했습니다. 잠시 후 다시 전화를 걸어주세요.")
        response.hangup()

    return Response(str(response), mimetype='text/xml')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
