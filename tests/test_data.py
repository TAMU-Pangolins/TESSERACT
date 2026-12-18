import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from nucres.data import (
    DATASET_SENTINEL,
    ensure_hfb_dataset,
    expected_hfb_filenames,
)
from nucres.hfb_adapter import resolve_density_paths


def build_test_archive(root: Path) -> tuple[Path, str]:
    source = root / "source"
    source.mkdir()
    for name in expected_hfb_filenames():
        (source / name).write_bytes(name.encode("ascii"))

    archive = root / "hfb-test.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(source.iterdir()):
            bundle.write(path, arcname=path.name)
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


class HostedDataTest(unittest.TestCase):
    def test_ensure_hfb_dataset_downloads_complete_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            temp = Path(tmpdir)
            archive, digest = build_test_archive(temp)
            cache = temp / "cache"

            installed = ensure_hfb_dataset(
                cache,
                archive_url=archive.as_uri(),
                archive_sha256=digest,
                show_progress=False,
            )

            self.assertEqual(installed, cache)
            self.assertTrue((cache / "z008.tab").is_file())
            self.assertTrue((cache / "z100.cor").is_file())
            self.assertTrue((cache / "z109.tab").is_file())
            self.assertTrue((cache / DATASET_SENTINEL).is_file())

    def test_complete_dataset_skips_download(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir)
            for name in expected_hfb_filenames():
                (cache / name).write_bytes(b"present")

            with patch("nucres.data.download_file") as download:
                installed = ensure_hfb_dataset(cache)

            self.assertEqual(installed, cache)
            download.assert_not_called()

    def test_resolver_installs_dataset_before_lookup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = Path(tmpdir)
            tab = cache / "z014.tab"
            cor = cache / "z014.cor"

            def fake_ensure(root):
                self.assertEqual(root, cache)
                tab.write_bytes(b"tab")
                cor.write_bytes(b"cor")
                return cache

            with patch("nucres.hfb_adapter.ensure_hfb_dataset", side_effect=fake_ensure):
                resolved_tab, resolved_cor = resolve_density_paths(14, data_root=cache)

            self.assertEqual(resolved_tab, tab)
            self.assertEqual(resolved_cor, cor)


class ResidualCorPathTest(unittest.TestCase):
    """The discrete-level cut (.cor n_high) must never drop silently to a fallback."""

    def test_empty_root_raises_and_never_downloads(self):
        from nucres.final_states import residual_cor_path
        with tempfile.TemporaryDirectory() as d, \
                patch("nucres.data.download_file") as download:
            with self.assertRaisesRegex(FileNotFoundError, "download_data.py"):
                residual_cor_path(d, 13)
            download.assert_not_called()
            self.assertEqual(sorted(Path(d).iterdir()), [])

    def test_incomplete_root_raises_even_if_this_cor_exists(self):
        from nucres.final_states import residual_cor_path
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "z013.cor").write_text("x")
            with self.assertRaises(FileNotFoundError):
                residual_cor_path(d, 13)

    def test_complete_root_returns_the_cor_or_none_where_ripl_has_none(self):
        from nucres.final_states import residual_cor_path
        with tempfile.TemporaryDirectory() as d:
            for name in expected_hfb_filenames():
                (Path(d) / name).write_text(name)
            self.assertEqual(residual_cor_path(d, 13), str(Path(d) / "z013.cor"))
            self.assertEqual(residual_cor_path(Path(d), 100), str(Path(d) / "z100.cor"))
            # RIPL-3 has no z008.cor (oxygen residuals) or Z > 100: the
            # measured-levels cut is intended there, so None, not an error.
            self.assertIsNone(residual_cor_path(d, 8))
            self.assertIsNone(residual_cor_path(d, 101))
            with patch("nucres.config.resolve_data_root", return_value=Path(d)):
                self.assertEqual(residual_cor_path(None, 13), str(Path(d) / "z013.cor"))


class CacheFallbackWarningTest(unittest.TestCase):
    def test_cache_fallback_warns_once_on_stderr(self):
        import contextlib
        import io
        from nucres import config
        with tempfile.TemporaryDirectory() as d, \
                patch.object(config, "CHECKOUT_DATA_ROOT", Path(d) / "absent"), \
                patch.object(config, "CACHE_DATA_ROOT", Path(d) / "cache"), \
                patch.object(config, "_warned_cache_fallback", False):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(config._default_data_root(), Path(d) / "cache")
                config._default_data_root()
            self.assertEqual(err.getvalue().count("WARNING"), 1)
            self.assertIn("NUCRES_DATA_ROOT", err.getvalue())
        with tempfile.TemporaryDirectory() as d, \
                patch.object(config, "CHECKOUT_DATA_ROOT", Path(d)), \
                patch.object(config, "_warned_cache_fallback", False):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(config._default_data_root(), Path(d))
            self.assertEqual(err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
