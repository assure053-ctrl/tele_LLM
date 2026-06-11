from flask import Flask, request, Response
from twilio.twiml.voice_response import VoiceResponse, Gather, Hangup # Hangup 추가
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

app = Flask(__name__)

# 1. Ollama 설정
BASE_URL = "http://localhost:11435"
MODEL_NAME = "qwen3:14b"

llm = OllamaLLM(
    model=MODEL_NAME,
    base_url=BASE_URL
)

# 2. 임베딩 모델 설정
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

# 3. 기존에 구축된 vector_1 디비 연결
vectorstore = Chroma(
    persist_directory="./vector_1",
    embedding_function=embeddings
)

@app.route("/voice", methods=['GET', 'POST'])
def voice():
    response = VoiceResponse()
    
    # timeout='12': 사용자가 말을 시작하기까지 12초 동안 기다립니다.
    # speechTimeout='1': 사용자가 말을 끝내고 1초간 침묵하면 말을 마친 것으로 간주합니다.
    gather = Gather(
        input='speech', 
        action='/respond', 
        language='ko-KR', 
        timeout='8', 
        speechTimeout='1'
    )

    # 첫 안내 멘트
    gather.say("안녕하세요. 무엇이든 물어보세요. 내부 지식을 바탕으로 답변해 드립니다.",
               voice='Polly.Seoyeon', language='ko-KR')

    response.append(gather)
    
    # 만약 Gather 자체가 실패하거나 오작동할 경우를 대비한 fallback action도 /respond로 보냅니다.
    response.redirect('/respond')
    return Response(str(response), mimetype='text/xml')

@app.route("/respond", methods=['GET', 'POST'])
def respond():
    user_speech = request.values.get('SpeechResult', '')
    response = VoiceResponse()

    if user_speech:
        print(f"사용자 목소리 질문: {user_speech}")

        try:
            # A. vector_1 디비에서 관련 지식 검색 (상위 2개)
            docs = vectorstore.similarity_search(user_speech, k=2)
            context = "\n".join([doc.page_content for doc in docs])

            # B. 검색된 정보를 기반으로 프롬프트 생성 (RAG)
            if context:
                print(f"참조할 지식 발견: {context[:50]}...") 
                prompt = f"""당신은 제공된 [내부 정보]를 바탕으로 답변하는 AI 상담원입니다.
                질문에 대해 반드시 [내부 정보]의 내용을 참고하여 1~2문장으로 아주 짧고 친절하게 한국어로 대답하세요.

                [내부 정보]:
                {context}

                [사용자 질문]: {user_speech}"""
            else:
                print("관련 지식을 찾지 못했습니다. 일반 답변으로 전환합니다.")
                prompt = f"너는 친절한 AI 상담원이야. 질문에 대해 1~2문장으로 아주 짧게 한국어로 대답해줘: {user_speech}"

            # C. Ollama 답변 생성
            ai_answer = llm.invoke(prompt)
            print(f"AI 음성 응답 내용: {ai_answer}")

            # D. Twilio에게 답변 읽어주라고 명령
            response.say(ai_answer, voice='Polly.Seoyeon', language='ko-KR')
            
            # 답변 후 다시 대화를 이어갈 수 있도록 /voice로 리다이렉트 (다시 12초 대기 시작)
            response.redirect('/voice')

        except Exception as e:
            print(f"검색/생성 에러: {e}")
            response.say("정보를 찾는 중에 일시적인 오류가 발생했습니다.", voice='Polly.Seoyeon', language='ko-KR')
            response.redirect('/voice')
    else:
        # 사용자가 12초 동안 아무 말도 하지 않은 경우 (SpeechResult가 비어있음)
        print("8초 동안 사용자의 입력이 없어 통화를 종료합니다.")
        response.say("일정 시간 동안 말씀이 없어 전화를 종료합니다. 감사합니다.", voice='Polly.Seoyeon', language='ko-KR')
        response.hangup() # 전화를 끊습니다.

    return Response(str(response), mimetype='text/xml')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
