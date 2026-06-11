import os
import requests
import time
from datetime import datetime
from flask import Flask, request, Response
from twilio.twiml.voice_response import VoiceResponse, Gather
from langchain_ollama import OllamaLLM

app = Flask(__name__)

# --- [설정 영역] ---
# 현재 ngrok 주소 확인 필수!
PUBLIC_URL = os.environ.get("NGROK_URL", "https://YOUR_NGROK_URL_HERE")  # 민감정보: 실제 URL은 환경변수로 설정

BASE_DIR = "/home/cngone1/tele"
VOICE_DIR = os.path.join(BASE_DIR, "voices")
TEXT_DIR = os.path.join(BASE_DIR, "texts")

# Twilio 인증 정보 (녹음 파일 다운로드에 필요할 수 있음)
# Twilio 콘솔 메인 화면에서 확인 가능합니다.
TWILIO_SID = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_TOKEN = os.environ["TWILIO_AUTH_TOKEN"]

llm = OllamaLLM(model="llama3", base_url="http://localhost:11435")
# ------------------

for folder in [VOICE_DIR, TEXT_DIR]:
    os.makedirs(folder, exist_ok=True)

@app.route("/voice", methods=['GET', 'POST'])
def voice():
    print(f"\n[EVENT] /voice 호출 (전화 연결됨)")
    response = VoiceResponse()
    
    # 1. Gather (사용자 음성 인식)
    # 멘트가 다 끝날 때까지 기다리도록 명시
    gather = Gather(
        input='speech', 
        action=f"{PUBLIC_URL}/respond", 
        language='ko-KR', 
        speechTimeout='auto',
        timeout=3 # 3초간 말이 없으면 종료
    )
    gather.say("안녕하세요, 시앤지원 AI 상담원입니다. 무엇을 도와드릴까요?", 
               voice='Polly.Seoyeon', language='ko-KR')
    response.append(gather)

    # 2. 통화 전체 녹음 (이 명령이 respond보다 뒤에 있으면 안 될 수 있음)
    response.record(action=f"{PUBLIC_URL}/handle-recording", maxLength=600)
    
    return Response(str(response), mimetype='text/xml')

@app.route("/respond", methods=['GET', 'POST'])
def respond():
    user_speech = request.values.get('SpeechResult', '')
    call_sid = request.values.get('CallSid', 'unknown')
    
    print(f"[EVENT] /respond 호출 - 인식된 말: {user_speech}")
    response = VoiceResponse()

    if user_speech:
        try:
            ai_answer = llm.invoke(f"한국어로 짧게 대답해: {user_speech}")
            print(f"[EVENT] AI 답변: {ai_answer}")
            
            # 텍스트 로그 기록
            log_path = os.path.join(TEXT_DIR, f"log_{datetime.now().strftime('%Y-%m-%d')}.txt")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now().strftime('%H:%M:%S')}] 유저: {user_speech} / AI: {ai_answer}\n")
            
            response.say(ai_answer, voice='Polly.Seoyeon', language='ko-KR')
        except Exception as e:
            print(f"[ERROR] Ollama 처리 실패: {e}")
    
    # 답변 후 다시 음성 인식 모드로
    response.redirect(f"{PUBLIC_URL}/voice")
    return Response(str(response), mimetype='text/xml')

@app.route("/handle-recording", methods=['POST'])
def handle_recording():
    recording_url = request.values.get('RecordingUrl')
    call_sid = request.values.get('CallSid', 'unknown')
    print(f"[EVENT] /handle-recording 호출 - URL: {recording_url}")
    
    if recording_url:
        try:
            time.sleep(5) # 인코딩 대기
            target_url = f"{recording_url}.mp3"
            
            # 인증 정보를 포함하여 다운로드 (파일이 안 읽히는 문제 해결책)
            rec_res = requests.get(target_url, auth=(TWILIO_SID, TWILIO_TOKEN))
            
            if rec_res.status_code == 200:
                filepath = os.path.join(VOICE_DIR, f"rec_{call_sid}.mp3")
                with open(filepath, 'wb') as f:
                    f.write(rec_res.content)
                print(f"[SUCCESS] 음성 파일 저장 완료: {filepath}")
        except Exception as e:
            print(f"[ERROR] 녹음 다운로드 실패: {e}")
            
    return "OK"

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
