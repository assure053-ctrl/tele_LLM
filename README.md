# tele

Twilio 음성 통화 + Ollama LLM + pgvector(RAG) 기반 전화 응대 서버.

## 구성
- `phone_server.py` — 메인 음성 응대 서버 (Twilio Webhook + RAG)
- `phone_server2.py`, `test.py` — 실험/테스트용 서버
- `embed.py` — 문서 임베딩 → pgvector 적재
- `vector_job1.py`, `vector_job2.py` — 벡터 적재 잡

## 실행 전 준비
환경변수 설정이 필요합니다. `.env.example` 을 복사해 값을 채우세요.

```bash
cp .env.example .env
set -a && source .env && set +a   # 또는 export 로 직접 주입
python phone_server.py
```

> ⚠️ Twilio 토큰 등 비밀값은 코드에 직접 넣지 말고 환경변수로 주입하세요.
