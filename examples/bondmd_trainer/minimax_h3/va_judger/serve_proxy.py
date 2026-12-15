"""Keep asynchronous BoN grouping separate from the upstream GPU model service."""
import argparse
from functools import partial
import json
import logging
import time
from pathlib import Path
import urllib.error
import urllib.request

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from grouped_reward import GroupedReward


class Candidate(BaseModel):
    uid: str
    index: int
    prompt: str
    path: str
    size: int = 4


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend-url', required=True, nargs='+')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8123)
    args = parser.parse_args()
    backends = [url.rstrip('/') for url in args.backend_url]
    for backend in backends:
        with urllib.request.urlopen(backend + '/health', timeout=5) as response:
            health = json.load(response)
            assert health['status'] == 'healthy', health
            assert health.get('structured_recovery') == 1, 'Restart backend to enable constrained recovery'
            assert health.get('scoring_revision') == 'bi033_noprefix_v2' and health.get('prefix_caching') is False, (
                'Restart backend with prefix caching disabled before new training', health)
            assert health.get('reward_protocol') == 'va_judger_bi033_avfix_v1', (
                'Restart this backend using the updated start_reward.sh before new training', health)

    def predict_one(backend, pairs, endpoint="/predict"):
        request = urllib.request.Request(backend + endpoint, data=json.dumps({'pairs': pairs}).encode(),
                                         headers={'Content-Type': 'application/json'})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read().decode()) from error
        if result.get('status') != 'success':
            raise RuntimeError(f'Invalid model response: {result}')
        logging.getLogger(__name__).info(
            "VA-Judger backend=%s pairs=%d request_seconds=%.3f",
            backend, len(pairs), time.monotonic() - start,
        )
        return result['results']

    # One serial consumer per backend; idle replicas take the next complete group.
    # Keep a group's twelve directions together, including bounded recovery.
    replicas = [(partial(predict_one, backend), partial(predict_one, backend, endpoint="/predict_scores"))
                for backend in backends]
    groups = GroupedReward(replicas[0][0], lambda **pair: pair, batch_groups=2, replicas=replicas)
    app = FastAPI()

    @app.get('/health')
    async def health():
        return {'status': 'healthy', 'group_size': 4, 'backends': backends, 'bidirectional': True, 'pairs_per_group': 12,
                'reward_protocol': 'va_judger_bi033_avfix_v1', 'batch_groups': groups.batch_groups,
                'scoring_revision': 'bi033_noprefix_v2', 'prefix_caching': False, 'batch_invariant': True}

    @app.post('/score_candidate')
    async def score_candidate(request: Candidate):
        if not Path(request.path).is_file():
            raise HTTPException(400, 'Candidate media missing')
        try:
            return await groups.submit(request.uid, request.index, request.prompt, request.path, request.size)
        except Exception as error:
            logging.getLogger(__name__).exception("VA-Judger candidate failed: uid=%s index=%s", request.uid, request.index)
            raise HTTPException(500, str(error)) from error

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
