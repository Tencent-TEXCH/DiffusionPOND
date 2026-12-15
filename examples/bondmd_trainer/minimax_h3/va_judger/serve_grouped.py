"""BoNDMD HTTP adapter using the unmodified upstream VA-Judger model."""
import asyncio
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from flow_grpo.server.qwen3omni_pair_reward_server import (
    PairItem, PredictRequest, Qwen3OmniPairRewardService, build_argparser, response_text,
)
from grouped_reward import GroupedReward
from structured_recovery import predict_scores


class Candidate(BaseModel):
    uid: str
    index: int
    prompt: str
    path: str
    size: int = 4


def main():
    args = build_argparser().parse_args()
    if args.prompt_mode != "dimension_scores":
        raise ValueError("Grouped reward requires dimension_scores")
    model = Qwen3OmniPairRewardService(args)
    groups = GroupedReward(model.predict, PairItem,
                           recover=lambda pairs: predict_scores(model, pairs, response_text))
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "healthy", "run_id": args.run_id, "model": args.model,
                "group_size": 4, "prompt_mode": args.prompt_mode}

    @app.post("/predict")
    async def predict(request: PredictRequest):
        # Retain the official API for parity/latency measurements.
        results = await asyncio.to_thread(model.predict, request.pairs)
        return {"status": "success", "results": results}

    @app.post("/score_candidate")
    async def score_candidate(request: Candidate):
        if not Path(request.path).is_file():
            raise HTTPException(400, "Candidate media missing")
        try:
            return await groups.submit(request.uid, request.index, request.prompt,
                                       request.path, request.size)
        except Exception as error:
            logging.getLogger(__name__).exception("VA-Judger candidate failed: uid=%s index=%s", request.uid, request.index)
            raise HTTPException(500, str(error)) from error

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
