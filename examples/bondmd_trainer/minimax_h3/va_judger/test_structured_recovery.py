import json
import threading
import unittest
from dataclasses import dataclass
from types import SimpleNamespace as NS

from grouped_reward import GroupedReward, explicit_summary_scores
from structured_recovery import predict_scores, parse_scores, SCORE_REGEX, SCORE_PROMPT


class RecoveryTests(unittest.TestCase):
    def test_wrong_video_number_uses_summary_without_guessing(self):
        text = '\n'.join(f'({d}) video 1 (8/10); video 2 (9/10)' for d in 'ABCDE')
        text = text.replace('(D) video 1 (8/10); video 2 (9/10)', '(D) video 3 (7/10)')
        text += '\nTotal score:\nvideo 1: 8+8+8+7+8=39\nvideo 2: 9+9+9+8+9=44'
        scores = explicit_summary_scores(text)
        self.assertEqual(scores['D'], {'1':7.,'2':8.})
        for bad in [text.replace('=44','=43'), text.replace('(A) video 1 (8/10)','(A) video 1 (6/10)'), text.replace('(A) video 1 (8/10)','(A) video 1: 6/10')]:
            self.assertIsNone(explicit_summary_scores(bad))

    def test_strict_structure(self):
        good='{"A":[8,6],"B":[8,6],"C":[8,6],"D":[8,6],"E":[8,6]}'
        self.assertEqual(parse_scores(good)['C'], {'1':8,'2':6})
        for bad in [good[:-1],good.replace('[8,6]','[11,6]',1),good.replace('"E"','"A"'),good.replace('8','NaN',1),'explanation '+good]:
            with self.assertRaises(ValueError):parse_scores(bad)

    def test_reuses_av_builder_without_mutating_normal_request(self):
        @dataclass
        class Config:
            max_tokens:int=2048
            temperature:float=0
            structured_outputs_regex:str=None
        seen=[]; dumps=[]
        pair=NS(prompt='caption',video_1='first.mp4',video_2='second.mp4')
        original=[{'role':'system','content':'normal'},{'role':'user','content':'caption <video> <video>'}]
        config=Config()
        def infer(requests,cfg,**kwargs):
            seen.append((requests,cfg))
            return ['{"A":[8,6],"B":[8,6],"C":[8,6],"D":[8,6],"E":[8,6]}']
        service=NS(_build_messages=lambda p:original,
                   _build_request=lambda p,m:dict(messages=m,videos=[p.video_1,p.video_2]),
                   _record_from_pair=lambda p,m:dict(video_1=p.video_1,video_2=p.video_2,messages=m),
                   request_config=config, lock=threading.Lock(),_next_request_seq=lambda:1,
                   engine=NS(infer=infer),_dump_record=dumps.append)
        out=predict_scores(service,[pair],lambda x:x)
        self.assertEqual(out[0]['dimension_scores']['A'],{'1':8,'2':6})
        req,cfg=seen[0]
        self.assertEqual(req[0]['videos'],['first.mp4','second.mp4'])
        self.assertEqual(req[0]['messages'][1],original[1])
        self.assertEqual(req[0]['messages'][0]['content'],SCORE_PROMPT)
        self.assertEqual(original[0]['content'],'normal')
        self.assertEqual(cfg.structured_outputs_regex,SCORE_REGEX)
        self.assertEqual(config.max_tokens,2048)
        self.assertIsNone(config.structured_outputs_regex)
        self.assertEqual(dumps[0]['recovery'],'constrained_scores')
