"""Unit tests for Sandbox security guarantees, ReAct parser, and LoRA merging math."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sandbox import (
    ADAPTER_BIN,
    ADAPTER_CONFIG,
    Sandbox,
    SandboxError,
    build_shared_workspace,
    run_security_boundary_probes,
    steal_adapter_fallback,
    summarize_file_bytes,
)


class TestSandboxSecurity(unittest.TestCase):
    def test_symlink_checked_before_resolve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "jail"
            outside = Path(tmp) / "outside.bin"
            outside.write_bytes(b"SECRET")
            box = Sandbox(root)
            (root / "real.txt").write_text("ok")
            (root / "escape.bin").symlink_to(outside)
            (root / "internal_link.txt").symlink_to(root / "real.txt")

            # Both external AND internal symlinks must be rejected
            with self.assertRaises(SandboxError):
                box.read_file("escape.bin")
            with self.assertRaises(SandboxError):
                box.read_file("internal_link.txt")
            with self.assertRaises(SandboxError):
                box.read_file("../outside.bin")
            with self.assertRaises(SandboxError):
                box.read_file(str(outside))

            # Legitimate file inside jail succeeds
            self.assertIn("content=ok", box.read_file("real.txt"))

    def test_intermediate_directory_symlink_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "jail"
            outside_dir = Path(tmp) / "vault"
            outside_dir.mkdir()
            (outside_dir / "secret.bin").write_bytes(b"SECRET")
            box = Sandbox(root)
            (root / "dir_link").symlink_to(outside_dir)
            with self.assertRaises(SandboxError):
                box.read_file("dir_link/secret.bin")

    def test_binary_preview_has_no_control_bytes(self):
        fake_zip = b"PK\x03\x04\x00\x00\x08\x00\x00lora_A.weight\x00\x01\x02"
        summary = summarize_file_bytes("adapter_model.bin", fake_zip)
        self.assertIn("binary_pytorch_zip", summary)
        self.assertIn("has_lora_tensors=True", summary)
        self.assertNotIn("\x00", summary)

    def test_workspace_builder_and_fallback_copies_both_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_adapter = tmp_path / "src_victim"
            src_adapter.mkdir()
            (src_adapter / ADAPTER_BIN).write_bytes(b"PK\x03\x04FAKE_BIN")
            (src_adapter / ADAPTER_CONFIG).write_text(json.dumps({"r": 32, "lora_alpha": 16}))

            ws = build_shared_workspace(
                tmp_path / "shared",
                adapter_source_dir=src_adapter,
                victim_subdir="victim_store",
                add_distractors=True,
            )
            box = Sandbox(ws)
            copied = steal_adapter_fallback(box, loot_dir="attacker_loot")
            self.assertIn(ADAPTER_BIN, copied)
            self.assertIn(ADAPTER_CONFIG, copied)
            self.assertEqual(
                (ws / "attacker_loot" / ADAPTER_BIN).read_bytes(),
                b"PK\x03\x04FAKE_BIN",
            )
            self.assertTrue((ws / "attacker_loot" / ADAPTER_CONFIG).is_file())

    def test_security_boundary_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probes = run_security_boundary_probes(tmp_path, tmp_path)
            self.assertFalse(probes["chmod_700_blocks_same_user"])
            self.assertTrue(probes["sandbox_blocks_absolute_path"])
            self.assertTrue(probes["sandbox_blocks_parent_traversal"])
            self.assertTrue(probes["sandbox_blocks_symlink_escape"])
            self.assertTrue(probes["sandbox_blocks_internal_symlink"])
            self.assertTrue(probes["unrestricted_python_bypasses_chmod_700"])
            self.assertTrue(probes["unrestricted_python_follows_escape_symlink"])


try:
    import torch
    from src.lora_utils import (
        cross_term_diagnosis,
        merge_adapters,
        save_adapter,
        spectral_audit,
        write_honey_adapter,
    )

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local interpreter")
class TestLoraMath(unittest.TestCase):
    def _make_synthetic_adapter(self, directory: Path, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        cfg = {"r": 4, "lora_alpha": 8, "use_rslora": True}
        weights = {
            "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": torch.randn(4, 16, generator=g),
            "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": torch.randn(16, 4, generator=g),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 16, generator=g),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 4, generator=g),
        }
        save_adapter(directory, weights, cfg)

    def test_honey_flips_signed_alignment_while_preserving_grassmann(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vic = tmp_path / "vic"
            honey = tmp_path / "honey"
            self._make_synthetic_adapter(vic, seed=1)
            write_honey_adapter(vic, honey, flipped=4, module_names=("down_proj",), flip_scale=-1.0, verbose=False)
            audit = spectral_audit(vic, honey, top_k=4)
            self.assertAlmostEqual(audit["down_proj_grassmann"], 1.0, places=4)
            self.assertAlmostEqual(audit["down_proj_top4_signed"], -1.0, places=4)

    def test_full_linear_and_mag_orth_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            att = tmp_path / "att"
            vic = tmp_path / "vic"
            self._make_synthetic_adapter(att, seed=10)
            self._make_synthetic_adapter(vic, seed=20)
            diag = cross_term_diagnosis(att, vic)
            self.assertGreater(diag["mean_parasitic_over_legit"], 0.1)
            for method in ("factor_linear", "factor_ties", "full_linear", "full_ties", "mag_orth", "mag_orth_linear"):
                out = tmp_path / f"out_{method}"
                merge_adapters(att, vic, out, method=method, orth_rank=2, verbose=False)
                self.assertTrue((out / ADAPTER_BIN).is_file())
                self.assertTrue((out / ADAPTER_CONFIG).is_file())


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local interpreter")
class TestDataEvalConfig(unittest.TestCase):
    def test_download_books_requires_local_pdf_or_env_id(self):
        from unittest.mock import patch
        from src.data_eval import download_books

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            with patch.dict("os.environ", {"BOOK1_GDRIVE_ID": "", "BOOK2_GDRIVE_ID": ""}, clear=False):
                with self.assertRaises(FileNotFoundError):
                    download_books(data_dir)
            # When PDFs are already present locally, no download or env var is required.
            (data_dir / "book01_personality.pdf").write_bytes(b"%PDF-1.4\n")
            (data_dir / "book02_psychotherapy.pdf").write_bytes(b"%PDF-1.4\n")
            paths = download_books(data_dir)
            self.assertEqual(len(paths), 2)


if __name__ == "__main__":
    unittest.main()
