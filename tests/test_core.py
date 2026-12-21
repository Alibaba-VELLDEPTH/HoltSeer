"""CPU checks for cache scheduling, state isolation and adapter compatibility.

Run from the repository root: python -m unittest discover -s tests -v
No pretrained model checkpoints are downloaded.
"""

import types
import unittest

import torch

from adapters.flux.cache import CacheManager
from adapters.qwen_image.cache import CacheManager as QwenCache
from holtseer.cache import CacheState


class CacheTests(unittest.TestCase):
    def test_refresh_schedule_and_reset(self):
        cache = CacheManager()
        for _ in range(50):
            cache.begin_step()
            cache.end_step()
        self.assertEqual(cache.summary["compute_step"], [0, 2, 4, 14, 24, 34, 44])
        cache.cache_dic["hidden_states_residual"]["img"].append(torch.ones(2))
        cache.reset()
        self.assertFalse(cache.cache_dic["hidden_states_residual"]["img"])
        self.assertEqual(cache.current_step, 0)
        self.assertEqual(sum(cache.steps_computation_mask), 3)

    def test_full_compute_and_short_schedule(self):
        for n, steps in ((1, 5), (10, 2)):
            cache = CacheManager(N=n, num_inference_steps=steps)
            flags = []
            for _ in range(steps):
                flags.append(cache.begin_step())
                cache.end_step()
            self.assertEqual(flags[0], False)
            if n == 1:
                self.assertFalse(any(flags))

    def test_explicit_mask_is_not_mutated(self):
        mask = [1, 0, 0, 0, 0]
        cache = CacheManager(N=2, num_inference_steps=5, steps_computation_mask=mask)
        for _ in range(5):
            cache.begin_step()
            cache.end_step()
        self.assertEqual(cache.summary["compute_step"], [0, 2, 4])
        self.assertEqual(mask, [1, 0, 0, 0, 0])
        cache.reset()
        self.assertEqual(cache.steps_computation_mask, mask)

    def test_k2_reduces_to_branchwise_linear_forecast(self):
        for alpha, beta in ((0, 0), (0.8, 0.3), (1, 1)):
            cache = CacheManager(cache_window=2, alpha=alpha, beta=beta, gamma=0.3)
            history = cache.cache_dic["hidden_states_residual"]["img"]
            history.extend([torch.tensor([2.0, 4.0]), torch.tensor([3.0, 2.0])])
            result = cache.holt_approximate("img")
            torch.testing.assert_close(result, torch.tensor([3.3, 1.4]))
            self.assertIs(history[-1], result)

    def test_cfg_histories_are_separate(self):
        cache = QwenCache()
        cache.update_cache("img", torch.zeros(2), torch.ones(2))
        cache.use_cfg = True
        cache.update_cache("img", torch.zeros(2), torch.full((2,), 5.0))
        self.assertTrue(torch.equal(cache.holt_approximate("img"), torch.full((2,), 5.0)))
        cache.use_cfg = False
        self.assertTrue(torch.equal(cache.holt_approximate("img"), torch.ones(2)))
        cache.reset()
        self.assertFalse(cache.use_cfg)

    def test_invalid_arguments_and_lifecycle(self):
        for kwargs in (
            {"N": 0},
            {"cache_window": 0},
            {"alpha": 1.1},
            {"gamma": float("nan")},
            {"Fn": -1},
        ):
            with self.assertRaises(ValueError):
                CacheManager(**kwargs)
        with self.assertRaises(ValueError):
            CacheManager(steps_computation_mask=[0] * 50)
        cache = CacheState(modes=("img",), num_inference_steps=1)
        with self.assertRaises(RuntimeError):
            cache.end_step()
        cache.begin_step()
        with self.assertRaises(RuntimeError):
            cache.begin_step()
        cache.end_step()
        with self.assertRaises(RuntimeError):
            cache.begin_step()


class AdapterTests(unittest.TestCase):
    def test_flux_full_compute_matches_stock_and_cache_is_finite(self):
        from diffusers import FluxTransformer2DModel
        from adapters.flux.forward import MyCacheForward

        torch.manual_seed(42)
        model = FluxTransformer2DModel(
            in_channels=4,
            out_channels=4,
            num_layers=2,
            num_single_layers=2,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            pooled_projection_dim=16,
            guidance_embeds=True,
            axes_dims_rope=(2, 2, 4),
        ).eval()
        stock_forward = model.forward
        inputs = dict(
            hidden_states=torch.randn(1, 4, 4),
            encoder_hidden_states=torch.randn(1, 3, 16),
            pooled_projections=torch.randn(1, 16),
            timestep=torch.tensor([0.5]),
            guidance=torch.tensor([3.5]),
            img_ids=torch.zeros(4, 3),
            txt_ids=torch.zeros(3, 3),
            return_dict=False,
        )
        with torch.inference_mode():
            reference = stock_forward(**inputs)[0]
            model.cache_manager = CacheManager(N=1, num_inference_steps=3)
            model.forward = types.MethodType(MyCacheForward, model)
            for _ in range(3):
                torch.testing.assert_close(model(**inputs)[0], reference, atol=0, rtol=0)
            model.cache_manager = CacheManager(N=3, num_inference_steps=5, max_warmup_steps=1)
            for _ in range(5):
                self.assertTrue(torch.isfinite(model(**inputs)[0]).all())
            model.cache_manager.reset()
            self.assertEqual(model.cache_manager.current_step, 0)
        self.assertEqual(FluxTransformer2DModel.forward, stock_forward.__func__)

    def test_qwen_full_compute_matches_stock_and_cache_is_finite(self):
        from diffusers import QwenImageTransformer2DModel
        from adapters.qwen_image.forward import MyCacheForward

        torch.manual_seed(42)
        model = QwenImageTransformer2DModel(
            in_channels=4,
            out_channels=1,
            num_layers=2,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=16,
            axes_dims_rope=(4, 6, 6),
        ).eval()
        inputs = dict(
            hidden_states=torch.randn(1, 4, 4),
            encoder_hidden_states=torch.randn(1, 3, 16),
            encoder_hidden_states_mask=torch.ones(1, 3, dtype=torch.long),
            timestep=torch.tensor([0.5]),
            img_shapes=[[(1, 2, 2)]],
            txt_seq_lens=[3],
            return_dict=False,
        )
        with torch.inference_mode():
            reference = model(**inputs)[0]
            model.cache_manager = QwenCache(N=1, num_inference_steps=3)
            model.forward = types.MethodType(MyCacheForward, model)
            for _ in range(3):
                model.cache_manager.begin_step()
                torch.testing.assert_close(model(**inputs)[0], reference, atol=0, rtol=0)
                model.cache_manager.end_step()
            model.cache_manager = QwenCache(N=3, num_inference_steps=5, max_warmup_steps=1)
            for _ in range(5):
                model.cache_manager.begin_step()
                self.assertTrue(torch.isfinite(model(**inputs)[0]).all())
                model.cache_manager.end_step()


if __name__ == "__main__":
    unittest.main()
