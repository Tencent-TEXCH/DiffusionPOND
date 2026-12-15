"""One constrained re-evaluation of malformed pairs using unchanged AV inputs."""
from dataclasses import replace
from datetime import datetime, timezone
import json
import re

NUMBER = r"(?:10(?:\.0{1,2})?|[0-9](?:\.[0-9]{1,2})?)"
SCORE_REGEX = r'\{' + ','.join(rf'"{d}":\[{NUMBER},{NUMBER}\]' for d in 'ABCDE') + r'\}'
SCORE_PROMPT = '''Evaluate these two audio/video files against the caption, using the same five dimensions:
A: match to the prompt (characters, content, or speech)
B: audio-visual consistency (lip sync, sound matches the image)
C: audio quality
D: video quality
E: completeness and coherence
Score each video from 1 to 10 on each dimension. Output only one JSON object with keys A,B,C,D,E in that order. Each value is [video_1_score,video_2_score]. No explanation, totals, or winner. Example format: {"A":[8,6],"B":[8,6],"C":[8,6],"D":[8,6],"E":[8,6]}'''


def parse_scores(text):
    if not isinstance(text, str) or re.fullmatch(SCORE_REGEX, text.strip()) is None:
        raise ValueError('Invalid constrained VA-Judger scores')
    values = json.loads(text)
    return {d: {'1': values[d][0], '2': values[d][1]} for d in 'ABCDE'}


def predict_scores(service, pairs, response_text):
    requests, records = [], []
    for pair in pairs:
        messages = [dict(m) for m in service._build_messages(pair)]
        messages[0] = {'role': 'system', 'content': SCORE_PROMPT}
        # The upstream builder supplies both videos and extracts their audio.
        requests.append(service._build_request(pair, messages))
        records.append(service._record_from_pair(pair, messages))
    config = replace(service.request_config, max_tokens=256, temperature=0,
                     structured_outputs_regex=SCORE_REGEX)
    with service.lock:
        seq = service._next_request_seq()
        responses = service.engine.infer(requests, config, use_tqdm=False)
    results = []
    for index, (record, response) in enumerate(zip(records, responses, strict=True)):
        text = response_text(response)
        # Dump malformed constrained output too; aggregation still fails closed.
        try:
            dimensions = parse_scores(text)
        except ValueError:
            dimensions = None
        record.update(completion=text, dimension_scores=dimensions, recovery='constrained_scores')
        service._dump_record(dict(timestamp=datetime.now(timezone.utc).isoformat(),
                                  request_seq=seq, batch_index=index, **record))
        results.append(record)
    return results


def install_recovery(namespace):
    # Reuse upstream request validation, model, lock and AV preprocessing.
    def predict_scores_endpoint(request):
        service = namespace['model_service']
        if service is None:
            raise namespace['HTTPException'](503, 'reward model is not initialized')
        try:
            return {'status': 'success', 'results': predict_scores(service, request.pairs, namespace['response_text'])}
        except Exception as error:
            raise namespace['HTTPException'](500, repr(error)) from error
    predict_scores_endpoint.__annotations__['request'] = namespace['PredictRequest']
    namespace['app'].post('/predict_scores')(predict_scores_endpoint)
