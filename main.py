import json
import time
import uuid
from typing import List, Optional

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from dsk.api import DeepSeekAPI, AuthenticationError, RateLimitError, CloudflareError
except ImportError:
    # Handle environment without dsk library gracefully for linter/initial setup
    DeepSeekAPI = None
    AuthenticationError = Exception
    RateLimitError = Exception
    CloudflareError = Exception


app = FastAPI(title="DeepSeek Proxy", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "deepseek-chat"
    messages: List[Message]
    stream: Optional[bool] = False

def get_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=401, 
            detail="Missing or invalid Authorization header. Expected 'Bearer <token>'"
        )
    return auth_header.split(" ")[1]

@app.get("/")
async def root():
    return {"status": "alive"}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    token = get_token(request)
    
    # Get the last message from user as the prompt
    prompt = ""
    for msg in reversed(req.messages):
        if msg.role == "user":
            prompt = msg.content
            break
            
    if not prompt:
        raise HTTPException(status_code=400, detail="No user message found in the request")

    if DeepSeekAPI is None:
        raise HTTPException(status_code=500, detail="deepseek4free library is not installed.")

    # Initialize DeepSeekAPI and create a session
    try:
        api = DeepSeekAPI(token)
        chat_id = api.create_chat_session()
    except Exception as e:
        # Catch errors from dsk.api like AuthenticationError, RateLimitError, CloudflareError
        raise HTTPException(status_code=500, detail=f"Failed to initialize DeepSeek session: {str(e)}")

    if req.stream:
        def stream_generator():
            try:
                for chunk in api.chat_completion(chat_id, prompt):
                    if chunk.get('type') == 'text':
                        chunk_id = f"chatcmpl-{uuid.uuid4()}"
                        data = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": req.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": chunk['content']},
                                    "finish_reason": None
                                }
                            ]
                        }
                        yield f"data: {json.dumps(data)}\n\n"
                    # Handle reasoning ('thinking') chunks if desired here
                    # elif chunk.get('type') == 'thinking':
                    #     pass
                        
                # End of stream
                yield "data: [DONE]\n\n"
            except Exception as e:
                # Log the error; cannot raise HTTPException after streaming starts
                print(f"Streaming error: {e}")
                
        return StreamingResponse(stream_generator(), media_type="text/event-stream")
    else:
        # Non-streaming response
        try:
            full_content = ""
            for chunk in api.chat_completion(chat_id, prompt):
                if chunk.get('type') == 'text':
                    full_content += chunk['content']
            
            response_id = f"chatcmpl-{uuid.uuid4()}"
            
            return JSONResponse({
                "id": response_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": full_content
                        },
                        "finish_reason": "stop"
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                }
            })
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")
