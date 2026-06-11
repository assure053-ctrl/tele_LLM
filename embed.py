import os
from flask import Flask, request
from twilio.twiml.voice_response import VoiceResponse, Gather
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_postgres import PGVector

app = Flask(__name__)

# --- 설정 (Docker 환경에 맞춤) ---
# 1. Ollama 설정 (기본 포트 11434 사용)
ollama_url = "http://localhost:11434"
embeddings = OllamaEmbeddings(model="llama3", base_url=ollama_url)
llm = Ollama(model="llama3", base_url=ollama_url)

# 2. PostgreSQL(pgvector) 설정
# 사용자/비밀번호/DB명은 실제 설정하신 값으로 수정하세요 (기본 postgres/postgres/vector_1 가정)
DB_USER = os.getenv("DB_USER", "myuser")
DB_PASS = os.getenv("DB_PASS", "changeme")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "vector_1")
CONNECTION_STRING = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
COLLECTION_NAME = "si_and_g_docs"

# 벡터 스토어 초기화
vectorstore = PGVector(
    connection=CONNECTION_STRING,
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    use_jsonb=True # pgvector 최신 라이브러리 권장 사항
)

# --- 통화 로직 ---

@app.route("/voice", methods=['GET', 'POST'])
def voice():
    response = VoiceResponse()
    
    # 고객의 음성을 인식하여 /respond로 전달
    # speechTimeout: 말을 멈추면 자동으로 인식 시작 (auto)
    gather = Gather(input='speech', action='/respond', language='ko-KR', speechTimeout='auto')
    gather.say("시앤지원 AI 상담원입니다. 무엇을 도와드릴까요?", 
               voice='Polly.Seoyeon', language='ko-KR')
    response.append(gather)
    
    # 입력이 없으면 다시 안내 (무한 루프 방지 및 연결 유지)
    response.redirect('/voice')
    return str(response)

@app.route("/respond", methods=['GET', 'POST'])
def respond():
    user_speech = request.values.get('SpeechResult', '')
    response = VoiceResponse()

    if user_speech:
        print(f"고객 질문: {user_speech}")
        
        # 3. RAG: DB에서 관련 정보 검색 (가장 유사한 조각 3개 추출)
        docs = vectorstore.similarity_search(user_speech, k=3)
        context = "\n".join([doc.page_content for doc in docs])
        
        # 4. Ollama 답변 생성
        prompt = (
            f"당신은 시앤지원의 친절한 상담원입니다. 아래 제공된 정보를 바탕으로만 답변하세요.\n\n"
            f"정보:\n{context}\n\n"
            f"질문: {user_speech}\n\n"
            f"답변(한국어로 짧고 친절하게):"
        )
        ai_answer = llm.invoke(prompt)
        print(f"AI 응답: {ai_answer}")
        
        # 음성 답변 출력
        response.say(ai_answer, voice='Polly.Seoyeon', language='ko-KR')
    else:
        response.say("말씀을 듣지 못했습니다. 다시 말씀해 주세요.", voice='Polly.Seoyeon', language='ko-KR')

    # 답변 후 다시 질문을 받기 위해 메인으로 리다이렉트 (끊김 방지)
    response.redirect('/voice')
    return str(response)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
