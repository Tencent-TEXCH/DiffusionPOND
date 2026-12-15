"""Exercise the real client, media exporter and async grouping without a GPU."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from aiohttp import web
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch
from verl import DataProto
from grouped_reward import GroupedReward
from verl_omni.reward_loop.reward_manager.multi import MultiVisualRewardManager


class ClientMediaTest(unittest.IsolatedAsyncioTestCase):
    async def test_four_candidates_preserve_audio_video_and_cleanup(self):
        inspected = []

        def predict(pairs):
            files = {p[k] for p in pairs for k in ("video_1", "video_2")}
            self.assertEqual(len(files), 4)
            for path in files:
                probe = json.loads(subprocess.check_output([
                    os.environ.get('FFPROBE', 'ffprobe'), '-v', 'error', '-count_frames', '-show_streams',
                    '-of', 'json', path], text=True))
                streams = {s['codec_type']: s for s in probe['streams']}
                self.assertEqual(int(streams['video']['nb_read_frames']), 8)
                self.assertIn('audio', streams)
                inspected.append(path)
            return [{'choice': 1, 'dimension_scores': {
                d: {'1': 8, '2': 6} for d in 'ABCDE'}} for _ in pairs]

        groups = GroupedReward(predict, lambda **kw: kw)

        async def handler(request):
            body = await request.json()
            score = await groups.submit(body['uid'], body['index'], body['prompt'], body['path'], body['size'])
            return web.json_response(score)

        app = web.Application()
        app.router.add_post('/score_candidate', handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            with tempfile.TemporaryDirectory() as folder:
                video = torch.zeros((8, 3, 32, 48), dtype=torch.uint8)
                # Include the actual streamed H3 layout [1, T, H, W, C].
                channels_last = video.permute(0, 2, 3, 1)
                videos = [video, channels_last.unsqueeze(0), video.unsqueeze(0), channels_last]
                audio = torch.sin(torch.arange(16000) * .03).unsqueeze(0)
                with initialize_config_dir(config_dir=str(Path.cwd() / 'verl_omni/trainer/config'), version_base=None):
                    config = compose(config_name='diffusion_trainer')
                config.reward.reward_model.enable = False
                config.reward.reward_functions = OmegaConf.create({'va_judger': {
                    'path': 'pkg://verl_omni.utils.reward_score.va_judger',
                    'name': 'compute_score', 'weight': 1.0, 'required': True,
                    'endpoint': f'http://127.0.0.1:{port}', 'media_dir': folder,
                }})
                manager = MultiVisualRewardManager(config, None, compute_score=None)
                data = [DataProto.from_dict(
                    tensors={'responses': (videos[i] + i).unsqueeze(0)},
                    non_tensors={
                        'data_source': ['test'], 'reward_model': [{'ground_truth': 'same caption'}],
                        'uid': ['uid'], '_rollout_seed_global_idx': [i],
                        'tool_extra_fields': [{'audio': audio, 'audio_sample_rate': 16000}],
                    }) for i in range(4)]
                scores = await asyncio.gather(*(manager.run_single(item) for item in data))
                self.assertEqual(len(scores), 4)
                for score in scores:
                    self.assertTrue(0 <= score['reward_score'] <= 1)
                    extra = score['reward_extra_info']
                    self.assertEqual(extra['reward/va_judger/pair_count'], 6)
                    self.assertEqual(extra['reward/va_judger/errors'], 0)
                    self.assertGreater(extra['reward/va_judger/encode_seconds'], 0)
                self.assertEqual(list(Path(folder).iterdir()), [])
                self.assertEqual(len(inspected), 4)
        finally:
            await groups.close()
            await runner.cleanup()


if __name__ == '__main__':
    unittest.main()
