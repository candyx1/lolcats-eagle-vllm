import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RepositoryLayoutTest(unittest.TestCase):
    def test_required_documents_exist(self):
        required = [
            "README.md",
            "LICENSE-LoLCATs",
            "LICENSE-vLLM",
            "docs/ARCHITECTURE.md",
            "docs/IMPLEMENTATION.md",
            "docs/DEBUGGING.md",
            "docs/EXPERIMENT_PLAN.md",
        ]
        for relative_path in required:
            self.assertTrue((ROOT / relative_path).is_file(), relative_path)

    def test_required_extension_files_exist(self):
        required = [
            "vllm_extension/examples/offline_inference/export_lolcats_eagle_dataset.py",
            "vllm_extension/examples/offline_inference/train_lolcats_eagle.py",
            "vllm_extension/vllm/model_executor/models/lolcats_eagle.py",
            "vllm_extension/vllm/transformers_utils/configs/lolcats_eagle.py",
            "patches/lolcats.patch",
            "patches/vllm.patch",
        ]
        for relative_path in required:
            self.assertTrue((ROOT / relative_path).is_file(), relative_path)

    def test_large_artifacts_are_not_committed(self):
        forbidden_suffixes = {".pt", ".pth", ".ckpt", ".wandb"}
        for path in ROOT.rglob("*"):
            if ".git" in path.parts or not path.is_file():
                continue
            self.assertNotIn(path.suffix.lower(), forbidden_suffixes, str(path))
            self.assertLess(path.stat().st_size, 10 * 1024 * 1024, str(path))


if __name__ == "__main__":
    unittest.main()
