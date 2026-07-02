"""
FastAPI wrapper around vLLM AsyncLLMEngine - correct way to serve
concurrent requests. The offline LLM class is not thread-safe;
discovered this under Locust load testing (see README).
"""

import time
import subprocess
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine

MODEL = "Qwen/Qwen2.5-3B-Instruct-AWQ"
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85

llm_engine = None
request_count = 0
total_tokens_generated = 0


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 200
    temperature: float = 0.0


class GenerateResponse(BaseModel):
    output: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_engine
    print(f"Loading {MODEL} (AsyncLLMEngine)...")
    engine_args = AsyncEngineArgs(
        model=MODEL,
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_model_len=MAX_MODEL_LEN,
        quantization="awq_marlin",
    )
    llm_engine = AsyncLLMEngine.from_engine_args(engine_args)
    print("Model loaded. API ready.")
    yield
    print("Shutting down.")


app = FastAPI(title="LoRA-Serving Engine API", lifespan=lifespan)


def get_gpu_memory_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        )
        return int(out.decode().strip().split("\n")[0])
    except Exception:
        return -1


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    global request_count, total_tokens_generated

    sampling_params = SamplingParams(temperature=req.temperature, max_tokens=req.max_tokens)
    request_id = str(uuid.uuid4())

    start = time.perf_counter()
    final_output = None
    async for output in llm_engine.generate(req.prompt, sampling_params, request_id):
        final_output = output
    end = time.perf_counter()

    output_text = final_output.outputs[0].text.strip()
    prompt_tokens = len(final_output.prompt_token_ids)
    output_tokens = len(final_output.outputs[0].token_ids)

    request_count += 1
    total_tokens_generated += output_tokens

    return GenerateResponse(
        output=output_text,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        latency_s=round(end - start, 3),
    )


@app.get("/stats")
def stats():
    return {
        "model": MODEL,
        "total_requests_served": request_count,
        "total_tokens_generated": total_tokens_generated,
        "gpu_memory_used_mb": get_gpu_memory_mb(),
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": llm_engine is not None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
