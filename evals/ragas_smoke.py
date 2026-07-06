"""Smoke test: score ONE sample on Faithfulness via RAGAS 0.4.3.
Validates the API shape before building the full runner."""

import asyncio
import evals.ragas_shim          # MUST be before any ragas import
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness
from app.config import settings

# Judge = Groq (8b) through an OpenAI-compatible client
client = AsyncOpenAI(api_key=settings.GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
judge = llm_factory("llama-3.1-8b-instant", provider="openai", client=client)

metric = Faithfulness(llm=judge)


async def main():
    inputs = [{
        "user_input": "What is HPA in Kubernetes?",
        "response": "HPA scales the number of pods based on CPU utilization.",
        "retrieved_contexts": [
            "Horizontal Pod Autoscaling automatically scales the number of pods "
            "in a deployment based on observed CPU utilization."
        ],
    }]
    scores = await metric.abatch_score(inputs)
    print("faithfulness score:", scores[0].value)


asyncio.run(main())