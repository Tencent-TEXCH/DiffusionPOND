"""CPU-only diagnostic checks; no FA3 import, CUDA calls, or GPU acceptance."""
import ast
import copy
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

SOURCE = Path(__file__).resolve().parents[1] / 'src/visual_rl/models/wan_attention.py'
spec = importlib.util.spec_from_file_location('wan_attention_cpu', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def rotation(enabled, rotary, *, boundary_stack=False, attention_dtype=None):
    # Execute the actual nested source without entering the CUDA attention ABI.
    tree = ast.parse(SOURCE.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'rotate')
    namespace = dict(torch=torch, self=types.SimpleNamespace(real_fp64_rope=enabled, rope_boundary_stack=boundary_stack), rotary_emb=rotary, dtype=attention_dtype)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['rotate']


class RopeCPU(unittest.TestCase):
    def test_outputs_and_gradients(self):
        rng = torch.Generator(device='cpu').manual_seed(183)
        self.cases = 0
        exact = [0, 0, 0]
        max_abs = [0.0, 0.0, 0.0]
        for dtype in (torch.bfloat16, torch.float32, torch.float64):
            for b, h, s, d in ((1, 1, 1, 2), (2, 3, 7, 64), (1, 12, 257, 128)):
                for layout in ('contiguous', 'transposed', 'sliced'):
                    shape = (b, h, s, d)
                    if layout == 'transposed':
                        x = torch.randn(b, s, h, d, generator=rng, dtype=dtype).transpose(1, 2)
                    elif layout == 'sliced':
                        x = torch.randn(b, h, s * 2, d, generator=rng, dtype=dtype)[:, :, ::2]
                    else:
                        x = torch.randn(shape, generator=rng, dtype=dtype)
                    for broadcast in (True, False):
                        rshape = (1, 1, s, d // 2) if broadcast else (b, h, s, d // 2)
                        # Noncontiguous frequency tables, including conjugate views.
                        angle = torch.randn(*rshape, 2, generator=rng, dtype=torch.float64)
                        rotary = torch.polar(torch.ones_like(angle), angle)[..., 0].conj()
                        weight = torch.randn(shape, generator=rng, dtype=dtype)
                        results = []
                        for enabled in (False, True):
                            inp = x.detach().requires_grad_()
                            freq = rotary.detach().requires_grad_()
                            out = rotation(enabled, freq)(inp)
                            self.assertEqual(out.dtype, dtype)
                            grads = torch.autograd.grad(out, (inp, freq), weight)
                            results.append((out, *grads))
                        for ref, actual in zip(*results):
                            torch.testing.assert_close(actual, ref, rtol=1e-12, atol=1e-12)
                        for i in range(3):
                            exact[i] += int(torch.equal(results[0][i], results[1][i]))
                            max_abs[i] = max(max_abs[i], (results[0][i] - results[1][i]).abs().max().item())
                        self.cases += 1
        print(f'rotation cases: {self.cases}; exact counts (output/input-grad/frequency-grad): {exact}; max absolute errors: {max_abs}; rtol=atol=1e-12')

    def test_boundary_stack_exact_casts_and_gradients(self):
        torch.manual_seed(718)
        cases = 0
        for source_dtype in (torch.float64, torch.float32, torch.bfloat16):
            for target_dtype in (torch.float32, torch.bfloat16):
                for layout in ('contiguous', 'transposed', 'sliced'):
                    if layout == 'transposed':
                        x = torch.randn(2, 7, 3, 64, dtype=source_dtype).transpose(1, 2)
                    elif layout == 'sliced':
                        x = torch.randn(2, 3, 14, 64, dtype=source_dtype)[:, :, ::2]
                    else:
                        x = torch.randn(2, 3, 7, 64, dtype=source_dtype)
                    angle = torch.randn(1, 1, 7, 32, dtype=torch.float64)
                    freq = torch.polar(torch.ones_like(angle), angle).conj()
                    weight = torch.randn(x.shape, dtype=target_dtype)
                    results = []
                    for enabled in (False, True):
                        inp = x.detach().requires_grad_()
                        r = freq.detach().requires_grad_()
                        out = rotation(True, r, boundary_stack=enabled,
                                       attention_dtype=target_dtype)(inp).to(target_dtype)
                        results.append((out, *torch.autograd.grad(out, (inp, r), weight)))
                    for expected, actual in zip(*results):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(results[0][0].stride(), results[1][0].stride())
                    cases += 1
        print(f'R07: {cases} exact output/input-gradient/frequency-gradient and layout comparisons')

    def test_boundary_double_rounding(self):
        # A unit rotation just below a BF16 rounding midpoint. Skipping the
        # native FP32 intermediate would differ from ideal direct rounding.
        # CPU torch may itself route FP64->BF16 through FP32, so compute the
        # nearest BF16 neighbor geometrically rather than using that cast.
        cosine = torch.tensor(1 - 2**-9 - 2**-27, dtype=torch.float64)
        sine = torch.sqrt(1 - cosine.square())
        rotary = torch.complex(cosine, sine).reshape(1, 1, 1, 1)
        x = torch.tensor([[[[1., 0.]]]], dtype=torch.float32)
        lower, upper = 1 - 2**-8, 1.0
        self.assertLess(cosine.item() - lower, upper - cosine.item())
        expected = rotation(True, rotary)(x).to(torch.bfloat16)
        actual = rotation(True, rotary, boundary_stack=True,
                          attention_dtype=torch.bfloat16)(x)
        self.assertEqual(expected.flatten()[0].item(), upper)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_boundary_stack_gradgrad(self):
        x = torch.randn(1, 2, 3, 4, dtype=torch.float64, requires_grad=True)
        r = torch.randn(1, 1, 3, 2, dtype=torch.complex128, requires_grad=True)
        fn = lambda a, b: rotation(True, b, boundary_stack=True,
                                  attention_dtype=torch.float64)(a)
        self.assertTrue(torch.autograd.gradcheck(fn, (x, r)))
        self.assertTrue(torch.autograd.gradgradcheck(fn, (x, r)))

    def test_gradcheck(self):
        x = torch.randn(1, 2, 3, 4, dtype=torch.float64, requires_grad=True)
        r = torch.randn(1, 1, 3, 2, dtype=torch.complex128, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: rotation(True, b)(a), (x, r)))
        self.assertTrue(torch.autograd.gradgradcheck(lambda a, b: rotation(True, b)(a), (x, r)))

    def test_processor(self):
        class Adapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Linear(8, 8)
                self.down = torch.nn.Linear(8, 2, bias=False)
                self.up = torch.nn.Linear(2, 8, bias=False)
            def forward(self, x):
                return self.base(x) + self.up(self.down(x))
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.heads, self.add_k_proj = 2, None
                self.to_q, self.to_k, self.to_v = Adapter(), Adapter(), Adapter()
                self.norm_q, self.norm_k = torch.nn.LayerNorm(8), torch.nn.LayerNorm(8)
                self.to_out = torch.nn.ModuleList([Adapter(), torch.nn.Identity()])
        calls = []
        def attention(q, k, v, *, causal):
            calls.append((q.dtype, k.dtype, v.dtype, causal))
            return torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        stub = types.SimpleNamespace(flash_attn_func=attention)
        with patch.dict(sys.modules, flash_attn_interface=stub):
            # Precision-preserving RoPE is on regardless of the optional bundle.
            for flag in (None, '0', '1'):
                with patch.dict(os.environ, {}, clear=True):
                    if flag is not None:
                        os.environ['POND_OPTIMIZE'] = flag
                    processor = module.WanFA3AttnProcessor()
                    self.assertTrue(processor.real_fp64_rope)
                    self.assertTrue(processor.rope_boundary_stack)
            for cross in (False, True):
                for use_rope in (False, True):
                    for boundary in (torch.float32, torch.bfloat16):
                        base = Attention()
                        hidden = torch.randn(2, 7, 8)
                        encoder = torch.randn(2, 7, 8)
                        rotary = torch.polar(torch.ones(1, 1, 7, 2, dtype=torch.float64), torch.randn(1, 1, 7, 2, dtype=torch.float64)) if use_rope else None
                        results = []
                        for enabled, boundary_stack in ((False, False), (True, False), (True, True)):
                            attn = copy.deepcopy(base)
                            x, enc = hidden.clone().requires_grad_(), encoder.clone().requires_grad_()
                            processor = module.WanFA3AttnProcessor()
                            processor.real_fp64_rope = enabled
                            processor.rope_boundary_stack = boundary_stack
                            # Stub only autocast state queries: no CUDA runtime use.
                            with patch.object(torch, 'is_autocast_enabled', return_value=boundary == torch.bfloat16), patch.object(torch, 'get_autocast_dtype', return_value=boundary):
                                out = processor(attn, x, enc if cross else None, rotary_emb=rotary)
                            inputs = (x, enc, *attn.parameters()) if cross else (x, *attn.parameters())
                            grads = torch.autograd.grad(out.square().sum(), inputs)
                            results.append((out, *grads))
                            self.assertEqual(calls[-1], (boundary, boundary, boundary, False))
                        for actual_result in results[1:]:
                            for ref, actual in zip(results[0], actual_result):
                                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
            attn = Attention()
            with self.assertRaises(ValueError):
                processor(attn, hidden, attention_mask=torch.ones(7))
            attn.add_k_proj = torch.nn.Identity()
            with self.assertRaises(ValueError):
                processor(attn, hidden)
        print('processor: original/R01/R07 across 8 self/cross, RoPE/no-RoPE, FP32/BF16 boundary cases; all adapter/input gradients exact')


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
