"""
FastAPI wrapper around vLLM AsyncLLMEngine, serving the AWQ base model with
3 task-specific LoRA adapters (sql, summarize, code) simultaneously.
Includes a rule-based router that picks the adapter based on keywords in
the request, applies each adapter's trained prompt template before
generation, and exposes Prometheus metrics for observability.
"""

import time
import subprocess
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.lora.request import LoRARequest

MODEL = "Qwen/Qwen2.5-3B-Instruct-AWQ"
MAX_MODEL_LEN = 4096
GPU_MEM_UTIL = 0.85

llm_engine = None
request_count = 0
total_tokens_generated = 0
adapter_request_counts = {"sql": 0, "summarize": 0, "code": 0, "none": 0}

# Prometheus metrics
REQUEST_COUNT = Counter("llm_requests_total", "Total requests served", ["adapter"])
REQUEST_LATENCY = Histogram("llm_request_latency_seconds", "Request latency", ["adapter"])
TOKENS_GENERATED = Counter("llm_tokens_generated_total", "Total tokens generated", ["adapter"])

ADAPTERS = {
    "sql": LoRARequest("sql-adapter", 1, "adapters/sql-adapter"),
    "summarize": LoRARequest("summarize-adapter", 2, "adapters/summarize-adapter"),
    "code": LoRARequest("code-adapter", 3, "adapters/code-adapter"),
}

ROUTER_KEYWORDS = {
    "sql": ["sql", "select", "query", "database", "table"],
    "code": ["function", "python", "code", "write a program", "algorithm", "class "],
    "summarize": ["summarize", "summary", "dialogue", "conversation", "tl;dr"],
}

# Prompt templates matching each adapter's training format.
ADAPTER_TEMPLATES = {
    "sql": "### Instruction:\nGiven the context, write a SQL query to answer the question.\n\n### Question:\n{prompt}\n\n### SQL:\n",
    "summarize": "### Instruction:\nSummarize the following dialogue.\n\n### Dialogue:\n{prompt}\n\n### Summary:\n",
    "code": "### Instruction:\n{prompt}\n\n### Response:\n",
}


def route_prompt(prompt: str) -> str:
    """Return the best-matching task name, or 'none' if no keywords match."""
    prompt_lower = prompt.lower()
    scores = {task: sum(1 for kw in kws if kw in prompt_lower) for task, kws in ROUTER_KEYWORDS.items()}
    best_task = max(scores, key=scores.get)
    return best_task if scores[best_task] > 0 else "none"


def apply_template(task: str, prompt: str) -> str:
    if task in ADAPTER_TEMPLATES:
        return ADAPTER_TEMPLATES[task].format(prompt=prompt)
    return prompt  # "none" -> pass through unmodified


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 200
    temperature: float = 0.0
    adapter: str | None = None  # manual override: "sql" | "summarize" | "code" | "none"


class GenerateResponse(BaseModel):
    output: str
    adapter_used: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_engine
    print(f"Loading {MODEL} with multi-LoRA support...")
    engine_args = AsyncEngineArgs(
        model=MODEL,
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_model_len=MAX_MODEL_LEN,
        quantization="awq_marlin",
        enable_lora=True,
        max_loras=3,
        max_lora_rank=8,
    )
    llm_engine = AsyncLLMEngine.from_engine_args(engine_args)
    print("Model loaded. API ready.")
    yield
    print("Shutting down.")


app = FastAPI(title="Multi-LoRA Serving Engine API", lifespan=lifespan)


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

    task = req.adapter if req.adapter in ADAPTERS or req.adapter == "none" else route_prompt(req.prompt)
    lora_request = ADAPTERS.get(task)  # None if task == "none" -> base model, no adapter
    formatted_prompt = apply_template(task, req.prompt)

    adapter_request_counts[task] += 1
    REQUEST_COUNT.labels(adapter=task).inc()

    sampling_params = SamplingParams(temperature=req.temperature, max_tokens=req.max_tokens, repetition_penalty=1.2)
    request_id = str(uuid.uuid4())

    start = time.perf_counter()
    final_output = None
    async for output in llm_engine.generate(formatted_prompt, sampling_params, request_id, lora_request=lora_request):
        final_output = output
    end = time.perf_counter()

    output_text = final_output.outputs[0].text.strip()
    prompt_tokens = len(final_output.prompt_token_ids)
    output_tokens = len(final_output.outputs[0].token_ids)

    request_count += 1
    total_tokens_generated += output_tokens
    REQUEST_LATENCY.labels(adapter=task).observe(end - start)
    TOKENS_GENERATED.labels(adapter=task).inc(output_tokens)

    return GenerateResponse(
        output=output_text,
        adapter_used=task,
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
        "requests_per_adapter": adapter_request_counts,
        "gpu_memory_used_mb": get_gpu_memory_mb(),
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": llm_engine is not None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
