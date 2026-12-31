"""No-network checks for the MAGI-2 installer."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import download


def metadata(self, repo, **kwargs):
    names = {
        "Qwen/Qwen3.5-27B": ["model.safetensors-00001-of-00011.safetensors", "README.md"],
        "sand-ai/MAGI-2-TurboVAED": ["model.safetensors"],
        "earlab/EAR_VAE": ["pretrained_weight/ear_vae_44k.pyt", "ignore.pyt"],
        "Wan-AI/Wan2.2-TI2V-5B": ["Wan2.2_VAE.pth", "ignore.pth"],
    }.get(repo, ["audio_latent_stats.safetensors", "model.safetensors.index.json"] +
          [f"model-{i:05d}-of-00041.safetensors" for i in range(1, 42)])
    return SimpleNamespace(sha="commit", siblings=[SimpleNamespace(rfilename=k, size=10**9) for k in names])


class DownloadTests(unittest.TestCase):
    def test_metadata_only(self):
        with (TemporaryDirectory() as tmp, patch.object(download.HfApi, "model_info", metadata),
              patch.object(download, "hf_hub_download") as single,
              patch.object(download, "snapshot_download") as snapshot):
            dest = Path(tmp) / "models"
            for fmt in download.VARIANTS:
                args = ["download.py", "--models-dir", str(dest), "--format", fmt, "--dry-run", "--i2v"]
                with patch("sys.argv", args), redirect_stdout(StringIO()) as out:
                    download.main()
                self.assertIn("Total 47.00 GB", out.getvalue())
                self.assertFalse(dest.exists())
            snapshot.assert_not_called()
            single.assert_not_called()

    def test_incomplete(self):
        with patch.object(download.HfApi, "model_info", return_value=SimpleNamespace(siblings=[])), \
                patch("sys.argv", ["download.py"]):
            with self.assertRaisesRegex(SystemExit, "incomplete"):
                download.main()
