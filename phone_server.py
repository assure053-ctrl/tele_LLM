from flask import Flask, request, Response
from twilio.twiml.voice_response import VoiceResponse, Gather
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import json, os, requests, threading
from datetime import datetime
from twilio.rest import Client

app = Flask(__name__)

# ─────────────────────────────────────
# 설정
# ─────────────────────────────────────
BASE_URL    = "http://localhost:11435"
MODEL_NAME  = "qwen2.5:3b"
ACCOUNT_SID = os.environ["TWILIO_ACCOUNT_SID"]
AUTH_TOKEN  = os.environ["TWILIO_AUTH_TOKEN"]
VOICE       = "Google.ko-KR-Neural2-A"
VOICES_DIR  = "/home/cngone1/tele/voices"
NGROK_URL   = os.environ.get("NGROK_URL", "https://YOUR_NGROK_URL_HERE")  # 민감정보: 실제 URL은 환경변수로 설정

os.makedirs(VOICES_DIR, exist_ok=True)

twilio_client = Client(ACCOUNT_SID, AUTH_TOKEN)
llm           = OllamaLLM(model=MODEL_NAME, base_url=BASE_URL)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

# 회사소개 DB
try:
    vectorstore_intro = Chroma(persist_directory="./vector_intro", embedding_function=embeddings)
    print("회사소개 DB 로드 완료")
except:
    vectorstore_intro = None
    print("회사소개 DB 없음")

# 취업 DB
try:
    vectorstore_jobs = Chroma(persist_directory="./vector_jobs", embedding_function=embeddings)
    print("취업 DB 로드 완료")
except:
    vectorstore_jobs = Chroma(persist_directory="./vector_1", embedding_function=embeddings)
    print("기본 DB로 대체")

# LLM 결과 임시 저장소
result_cache = {}
result_lock  = threading.Lock()


# ─────────────────────────────────────
# 공통 함수
# ─────────────────────────────────────
def check_back(prev='/voice'):
    digit = request.values.get('Digits', '')
    if digit == '#':
        response = VoiceResponse()
        response.say("이전 메뉴로 돌아갑니다.", voice=VOICE, language='ko-KR')
        response.redirect(prev)
        return Response(str(response), mimetype='text/xml')
    return None


def save_speech(caller, menu, speech):
    """✅ 음성 입력을 즉시 텍스트로 저장"""
    now      = datetime.now()
    filepath = os.path.join(VOICES_DIR, f"{now.strftime('%Y%m%d')}.txt")
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(f"[{now.strftime('%H:%M:%S')}] [{menu}] 발신:{caller} → {speech}\n")
    print(f"음성 저장: [{menu}] {speech}")


def save_text(caller, question, answer):
    """✅ 질문 + AI 답변 쌍 저장"""
    now      = datetime.now()
    filepath = os.path.join(VOICES_DIR, f"{now.strftime('%Y%m%d')}.txt")
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(f"{'='*50}\n")
        f.write(f"시간   : {now.strftime('%Y%m%d %H:%M:%S')}\n")
        f.write(f"발신자 : {caller}\n")
        f.write(f"질문   : {question}\n")
        f.write(f"AI답변 : {answer}\n")
    print(f"텍스트 저장: {filepath}")


def transcribe_audio(filepath):
    """✅ Whisper로 mp3 → 텍스트 변환 후 저장"""
    def run():
        try:
            import whisper
            print(f"Whisper 전사 시작: {filepath}")
            model      = whisper.load_model("small")          # base/small/medium
            result     = model.transcribe(filepath, language="ko")
            trans_text = result["text"].strip()

            trans_path = filepath.replace('.mp3', '_전사.txt')
            with open(trans_path, 'w', encoding='utf-8') as f:
                f.write(f"[녹음파일] {os.path.basename(filepath)}\n")
                f.write(f"[전사내용]\n{trans_text}\n")

            # 날짜 txt에도 기록
            date_str  = datetime.now().strftime('%Y%m%d')
            daily_txt = os.path.join(VOICES_DIR, f"{date_str}.txt")
            with open(daily_txt, 'a', encoding='utf-8') as f:
                f.write(f"[Whisper전사] {os.path.basename(filepath)}\n")
                f.write(f"{trans_text}\n")

            print(f"Whisper 전사 완료: {trans_path}")
        except ImportError:
            print("Whisper 미설치 - pip install openai-whisper 로 설치하세요")
        except Exception as e:
            print(f"Whisper 전사 실패: {e}")

    t = threading.Thread(target=run)
    t.daemon = True
    t.start()


def run_in_background(key, func):
    """LLM 함수를 백그라운드 스레드로 실행"""
    with result_lock:
        result_cache[key] = None

    def worker():
        try:
            result = func()
        except Exception as e:
            print(f"LLM 에러 [{key}]: {e}")
            result = "죄송합니다, 잠시 후 다시 말씀해 주세요."
        with result_lock:
            result_cache[key] = result
        print(f"LLM 완료 [{key}]: {result}")

    t = threading.Thread(target=worker)
    t.daemon = True
    t.start()


def start_recording_async(call_sid):
    """2초 대기 후 녹음 시작"""
    import time
    time.sleep(2)
    try:
        twilio_client.calls(call_sid).recordings.create(
            recording_status_callback=f"{NGROK_URL}/recording_callback",
            recording_status_callback_method='POST'
        )
        print(f"녹음 시작 성공: {call_sid}")
    except Exception as e:
        print(f"녹음 시작 실패: {e}")


def detect_menu_intent(speech):
    intro_kw   = ['회사', '소개', '시앤지원']
    jobs_kw    = ['취업', '이력서', '면접', '채용', '구직']
    contact_kw = ['연락', '전화', '남기', '번호']
    for kw in intro_kw:
        if kw in speech: return 'intro'
    for kw in jobs_kw:
        if kw in speech: return 'jobs'
    for kw in contact_kw:
        if kw in speech: return 'contact'
    return 'unknown'


# ─────────────────────────────────────
# 메인 메뉴
# ─────────────────────────────────────
@app.route("/voice", methods=['GET', 'POST'])
def voice():
    attempts = int(request.values.get('attempts', 0))
    call_sid = request.values.get('CallSid', '')
    response = VoiceResponse()

    if attempts == 0 and call_sid:
        t = threading.Thread(target=start_recording_async, args=(call_sid,))
        t.daemon = True
        t.start()

    if attempts >= 3:
        response.say("버튼 입력이 없어 전화를 종료합니다. 감사합니다.",
                     voice=VOICE, language='ko-KR')
        response.hangup()
        return Response(str(response), mimetype='text/xml')

    gather = Gather(
        input='dtmf speech',
        num_digits='1',
        action='/menu',
        timeout='10',
        language='ko-KR',
        speechTimeout='auto',
        finishOnKey=''
    )
    gather.say(
        "안녕하세요, 시앤지원입니다. "
        "1번은 회사소개, "
        "2번은 취업관련 내용, "
        "3번은 연락처 남기기입니다. "
        "원하시는 번호를 눌러주세요.",
        voice=VOICE, language='ko-KR'
    )
    response.append(gather)
    response.redirect(f'/voice?attempts={attempts + 1}')
    return Response(str(response), mimetype='text/xml')


@app.route("/menu", methods=['GET', 'POST'])
def menu():
    digit    = request.values.get('Digits', '')
    speech   = request.values.get('SpeechResult', '').strip()
    caller   = request.values.get('From', '번호없음')
    response = VoiceResponse()

    # ✅ 메뉴에서 음성 입력 시 저장
    if speech:
        save_speech(caller, '메인메뉴', speech)

    if digit == '1':
        response.redirect('/intro')
    elif digit == '2':
        response.redirect('/jobs')
    elif digit == '3':
        response.redirect('/contact')
    elif speech:
        intent = detect_menu_intent(speech)
        if intent == 'intro':
            response.redirect('/intro')
        elif intent == 'jobs':
            response.redirect('/jobs')
        elif intent == 'contact':
            response.redirect('/contact')
        else:
            response.say("죄송합니다. 다시 말씀해 주시거나 번호를 눌러주세요.",
                         voice=VOICE, language='ko-KR')
            response.redirect('/voice')
    else:
        response.say("잘못 누르셨습니다. 다시 선택해 주세요.",
                     voice=VOICE, language='ko-KR')
        response.redirect('/voice')

    return Response(str(response), mimetype='text/xml')


# ─────────────────────────────────────
# 1번 - 회사소개
# ─────────────────────────────────────
@app.route("/intro", methods=['GET', 'POST'])
def intro():
    back = check_back('/voice')
    if back: return back

    call_sid  = request.values.get('CallSid', '')
    cache_key = f"intro_{call_sid}"
    response  = VoiceResponse()

    with result_lock:
        already = cache_key in result_cache

    if not already:
        def generate_intro():
            if vectorstore_intro:
                docs    = vectorstore_intro.similarity_search("회사소개 전체 개요", k=3)
                context = "\n".join([doc.page_content for doc in docs])
                prompt  = f"""아래 회사 정보를 바탕으로 전화 안내 멘트를 2~3문장으로 자연스럽게 만들어주세요.
딱딱하지 않고 친절한 말투로, 전화 음성 안내에 적합하게 작성해주세요.

[회사 정보]:
{context}"""
                return llm.invoke(prompt)
            return "다양한 취업 관련 내용을 제공합니다."

        run_in_background(cache_key, generate_intro)

        response.say(
            "시앤지원 회사에 대하여 소개해드리겠습니다. "
            "궁금한 것이 있다면 바로 문의하셔도 됩니다.",
            voice=VOICE, language='ko-KR'
        )
        response.pause(length=2)
        response.redirect(f'/intro_ready?call_sid={call_sid}')
        return Response(str(response), mimetype='text/xml')

    response.redirect(f'/intro_ready?call_sid={call_sid}')
    return Response(str(response), mimetype='text/xml')


@app.route("/intro_ready", methods=['GET', 'POST'])
def intro_ready():
    back = check_back('/voice')
    if back: return back

    call_sid  = request.values.get('call_sid', '') or request.values.get('CallSid', '')
    cache_key = f"intro_{call_sid}"
    response  = VoiceResponse()

    with result_lock:
        result = result_cache.get(cache_key)

    if result is None:
        response.pause(length=3)
        response.redirect(f'/intro_ready?call_sid={call_sid}')
        return Response(str(response), mimetype='text/xml')

    with result_lock:
        intro_text = result_cache.pop(cache_key, "시앤지원에 대해 안내드리겠습니다.")

    gather = Gather(
        input='dtmf speech',
        num_digits='1',
        action=f'/intro_respond?call_sid={call_sid}',
        language='ko-KR',
        speechTimeout='auto',
        timeout='10',
        finishOnKey=''
    )
    gather.say(
        f"{intro_text} "
        "더 궁금하신 점을 말씀해 주시거나, "
        "이전 메뉴로 돌아가시려면 우물정 버튼을 눌러주세요.",
        voice=VOICE, language='ko-KR'
    )
    response.append(gather)
    response.say("응답이 없어 전화를 종료합니다. 감사합니다.",
                 voice=VOICE, language='ko-KR')
    response.hangup()
    return Response(str(response), mimetype='text/xml')


@app.route("/intro_respond", methods=['GET', 'POST'])
def intro_respond():
    back = check_back('/voice')
    if back: return back

    call_sid  = request.values.get('call_sid', '') or request.values.get('CallSid', '')
    speech    = request.values.get('SpeechResult', '').strip()
    caller    = request.values.get('From', '번호없음')
    response  = VoiceResponse()

    if speech and vectorstore_intro:
        print(f"[회사소개 질문] {speech}")
        save_speech(caller, '회사소개', speech)     # ✅ 즉시 저장

        cache_key = f"intro_ans_{call_sid}_{datetime.now().strftime('%H%M%S')}"

        def generate_answer():
            docs    = vectorstore_intro.similarity_search(speech, k=2)
            context = "\n".join([doc.page_content for doc in docs])
            prompt  = f"""당신은 시앤지원 안내 AI입니다.
[회사 정보]를 바탕으로 1~2문장으로 짧고 친절하게 한국어로 답변하세요.

[회사 정보]:
{context}

[질문]: {speech}"""
            return llm.invoke(prompt)

        run_in_background(cache_key, generate_answer)

        response.say("잠시만요.", voice=VOICE, language='ko-KR')
        response.pause(length=2)
        response.redirect(
            f'/intro_answer?key={cache_key}'
            f'&caller={requests.utils.quote(caller)}'
            f'&q={requests.utils.quote(speech)}'
            f'&call_sid={call_sid}'
        )
    else:
        response.redirect(f'/intro_ready?call_sid={call_sid}')

    return Response(str(response), mimetype='text/xml')


@app.route("/intro_answer", methods=['GET', 'POST'])
def intro_answer():
    back = check_back('/voice')
    if back: return back

    cache_key = request.values.get('key', '')
    caller    = request.values.get('caller', '번호없음')
    question  = request.values.get('q', '')
    call_sid  = request.values.get('call_sid', '')
    response  = VoiceResponse()

    with result_lock:
        result = result_cache.get(cache_key)

    if result is None:
        response.pause(length=3)
        response.redirect(
            f'/intro_answer?key={cache_key}'
            f'&caller={requests.utils.quote(caller)}'
            f'&q={requests.utils.quote(question)}'
            f'&call_sid={call_sid}'
        )
        return Response(str(response), mimetype='text/xml')

    with result_lock:
        answer = result_cache.pop(cache_key, "")

    save_text(caller, question, answer)          # ✅ Q&A 쌍 저장
    response.say(answer, voice=VOICE, language='ko-KR')
    response.redirect(f'/intro_ready?call_sid={call_sid}')
    return Response(str(response), mimetype='text/xml')


# ─────────────────────────────────────
# 2번 - 취업관련 문의
# ─────────────────────────────────────
@app.route("/jobs", methods=['GET', 'POST'])
def jobs():
    back = check_back('/voice')
    if back: return back

    response = VoiceResponse()
    response.say(
        "회사의 취업규칙에 대하여 설명 드리겠습니다. "
        "중간에 궁금한 것이 있다면 질문 하셔도 됩니다.",
        voice=VOICE, language='ko-KR'
    )
    response.pause(length=1)
    response.redirect('/jobs_ask')
    return Response(str(response), mimetype='text/xml')


@app.route("/jobs_ask", methods=['GET', 'POST'])
def jobs_ask():
    back = check_back('/voice')
    if back: return back

    response = VoiceResponse()
    gather   = Gather(
        input='dtmf speech',
        action='/jobs_respond',
        language='ko-KR',
        timeout='10',
        speechTimeout='auto',
        finishOnKey=''
    )
    gather.say(
        "취업 관련 문의사항을 말씀해 주세요. "
        "이전 메뉴는 샵 버튼입니다.",
        voice=VOICE, language='ko-KR'
    )
    response.append(gather)
    response.say("응답이 없어 전화를 종료합니다. 감사합니다.",
                 voice=VOICE, language='ko-KR')
    response.hangup()
    return Response(str(response), mimetype='text/xml')


@app.route("/jobs_respond", methods=['GET', 'POST'])
def jobs_respond():
    back = check_back('/voice')
    if back: return back

    call_sid    = request.values.get('CallSid', '')
    user_speech = request.values.get('SpeechResult', '').strip()
    caller      = request.values.get('From', '번호없음')
    response    = VoiceResponse()

    if user_speech:
        print(f"[취업문의] {user_speech}")
        save_speech(caller, '취업문의', user_speech)    # ✅ 즉시 저장

        cache_key = f"jobs_{call_sid}_{datetime.now().strftime('%H%M%S')}"

        def generate_jobs():
            docs    = vectorstore_jobs.similarity_search(user_speech, k=2)
            context = "\n".join([doc.page_content for doc in docs])
            if context:
                prompt = f"""당신은 시앤지원 취업 전문 AI 상담원입니다.
[취업 정보]만 참고하여 1~2문장으로 짧고 친절하게 한국어로 답변하세요.
취업과 관련 없는 질문은 '취업 관련 질문만 답변 가능합니다'라고 답하세요.

[취업 정보]:
{context}

[질문]: {user_speech}"""
            else:
                prompt = (f"취업 관련 질문에만 1~2문장으로 한국어로 답하세요. "
                          f"관련 없으면 '취업 관련 질문만 답변 가능합니다'라고 하세요. "
                          f"질문: {user_speech}")
            return llm.invoke(prompt)

        run_in_background(cache_key, generate_jobs)

        response.say("잠시만요.", voice=VOICE, language='ko-KR')
        response.pause(length=2)
        response.redirect(
            f'/jobs_ready?key={cache_key}'
            f'&caller={requests.utils.quote(caller)}'
            f'&q={requests.utils.quote(user_speech)}'
        )
    else:
        response.redirect('/jobs_ask')

    return Response(str(response), mimetype='text/xml')


@app.route("/jobs_ready", methods=['GET', 'POST'])
def jobs_ready():
    back = check_back('/voice')
    if back: return back

    cache_key = request.values.get('key', '')
    caller    = request.values.get('caller', '번호없음')
    question  = request.values.get('q', '')
    response  = VoiceResponse()

    with result_lock:
        result = result_cache.get(cache_key)

    if result is None:
        response.pause(length=3)
        response.redirect(
            f'/jobs_ready?key={cache_key}'
            f'&caller={requests.utils.quote(caller)}'
            f'&q={requests.utils.quote(question)}'
        )
        return Response(str(response), mimetype='text/xml')

    with result_lock:
        answer = result_cache.pop(cache_key, "")

    save_text(caller, question, answer)          # ✅ Q&A 쌍 저장
    response.say(answer, voice=VOICE, language='ko-KR')
    response.redirect('/jobs_ask')
    return Response(str(response), mimetype='text/xml')


# ─────────────────────────────────────
# 녹음 콜백 (mp3 저장 + Whisper 전사)
# ─────────────────────────────────────
@app.route("/recording_callback", methods=['GET', 'POST'])
def recording_callback():
    recording_url = request.values.get('RecordingUrl', '')
    call_sid      = request.values.get('CallSid', '')

    if not recording_url:
        return Response('No URL', 400)

    try:
        now      = datetime.now()
        filename = now.strftime('%Y%m%d_%H%M%S') + f"_{call_sid[:8]}.mp3"
        filepath = os.path.join(VOICES_DIR, filename)

        audio = requests.get(
            f"{recording_url}.mp3",
            auth=(ACCOUNT_SID, AUTH_TOKEN),
            timeout=30
        )
        with open(filepath, 'wb') as f:
            f.write(audio.content)

        print(f"녹음 저장 완료: {filepath}")

        # 날짜 txt에 녹음파일명 기록
        daily_txt = os.path.join(VOICES_DIR, f"{now.strftime('%Y%m%d')}.txt")
        with open(daily_txt, 'a', encoding='utf-8') as f:
            f.write(f"{'='*50}\n")
            f.write(f"녹음파일: {filename}\n")

        # ✅ Whisper로 mp3 → 텍스트 전사 (백그라운드)
        transcribe_audio(filepath)

    except Exception as e:
        print(f"녹음 다운로드 실패: {e}")

    return Response('OK', 200)


# ─────────────────────────────────────
# 3번 - 연락처
# ─────────────────────────────────────
@app.route("/contact", methods=['GET', 'POST'])
def contact():
    back = check_back('/voice')
    if back: return back

    response = VoiceResponse()
    gather   = Gather(
        input='dtmf',
        action='/contact_save',
        finishOnKey='#',
        timeout='10'
    )
    gather.say(
        "전화번호를 입력 후 샵 버튼을 눌러주세요. "
        "이전 메뉴는 바로 샵 버튼입니다.",
        voice=VOICE, language='ko-KR'
    )
    response.append(gather)
    response.say("응답이 없어 전화를 종료합니다. 감사합니다.",
                 voice=VOICE, language='ko-KR')
    response.hangup()
    return Response(str(response), mimetype='text/xml')


@app.route("/contact_save", methods=['GET', 'POST'])
def contact_save():
    digits        = request.values.get('Digits', '')
    caller_number = request.values.get('From', '번호없음')
    response      = VoiceResponse()

    if digits == '' or digits == '#':
        response.say("이전 메뉴로 돌아갑니다.", voice=VOICE, language='ko-KR')
        response.redirect('/voice')
        return Response(str(response), mimetype='text/xml')

    if len(digits) < 10:
        response.say("전화번호가 너무 짧습니다. 다시 입력해 주세요.",
                     voice=VOICE, language='ko-KR')
        response.redirect('/contact')
        return Response(str(response), mimetype='text/xml')

    contact_data = {
        'time'   : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'caller' : caller_number,
        'phone'  : digits
    }
    with open(os.path.join(VOICES_DIR, 'contacts.json'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(contact_data, ensure_ascii=False) + '\n')

    print(f"연락처 저장: {contact_data}")

    response.say(
        "연락처가 접수되었습니다. "
        "빠른 시일 내에 연락드리겠습니다. 감사합니다.",
        voice=VOICE, language='ko-KR'
    )
    response.hangup()
    return Response(str(response), mimetype='text/xml')


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
