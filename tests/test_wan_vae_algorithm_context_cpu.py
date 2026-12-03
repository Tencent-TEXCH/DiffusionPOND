import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from visual_rl.models.wan_decode import _algorithm_search_context


class AlgorithmSearchContextTests(unittest.TestCase):
    def test_preserves_modes_and_restores_on_exception(self):
        vae=SimpleNamespace(training=False)
        for initial in (False, True):
            with self.subTest(initial=initial), torch.backends.cudnn.flags(
                enabled=False, benchmark=initial, deterministic=True, allow_tf32=False):
                with patch.dict(os.environ, {"POND_OPTIMIZE":"1"}):
                    with self.assertRaisesRegex(RuntimeError, "sentinel"):
                        with _algorithm_search_context(vae):
                            self.assertTrue(torch.backends.cudnn.benchmark)
                            self.assertFalse(torch.backends.cudnn.enabled)
                            self.assertTrue(torch.backends.cudnn.deterministic)
                            self.assertFalse(torch.backends.cudnn.allow_tf32)
                            raise RuntimeError("sentinel")
                self.assertEqual(torch.backends.cudnn.benchmark,initial)
                self.assertFalse(torch.backends.cudnn.enabled)
                self.assertTrue(torch.backends.cudnn.deterministic)
                self.assertFalse(torch.backends.cudnn.allow_tf32)

    def test_default_off_and_training_fallback(self):
        for flag,training in (("0",False),("",False),("1",True)):
            with self.subTest(flag=flag,training=training), patch.dict(
                os.environ,{"POND_OPTIMIZE":flag}):
                with torch.backends.cudnn.flags(benchmark=False):
                    with _algorithm_search_context(SimpleNamespace(training=training)):
                        self.assertFalse(torch.backends.cudnn.benchmark)

if __name__=="__main__":unittest.main()
