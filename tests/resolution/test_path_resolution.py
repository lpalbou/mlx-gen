import json
from unittest.mock import patch

import pytest

from mflux.models.bonsai_image.weights.bonsai_image_weight_definition import BonsaiImageWeightDefinition
from mflux.models.common.download_policy import allow_downloads
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition


class TestPathResolutionNone:
    @pytest.mark.fast
    def test_none_returns_none(self):
        result = PathResolution.resolve(path=None)
        assert result is None


class TestPathResolutionLocal:
    @pytest.mark.fast
    def test_existing_local_path(self, tmp_path):
        model_dir = tmp_path / "my-model"
        model_dir.mkdir()

        result = PathResolution.resolve(path=str(model_dir))

        assert result == model_dir

    @pytest.mark.fast
    def test_expands_home_directory(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        model_dir = tmp_path / "models" / "test"
        model_dir.mkdir(parents=True)

        result = PathResolution.resolve(path="~/models/test")

        assert result == model_dir

    @pytest.mark.fast
    def test_local_path_with_slash_preferred_over_huggingface(self, tmp_path):
        # Create a local path that looks like org/model
        org_dir = tmp_path / "org"
        org_dir.mkdir()
        model_dir = org_dir / "model"
        model_dir.mkdir()

        result = PathResolution.resolve(path=str(model_dir))

        assert result == model_dir

    @pytest.mark.fast
    def test_relative_path_not_treated_as_huggingface(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        model_dir = tmp_path / "org" / "model"
        model_dir.mkdir(parents=True)

        result = PathResolution.resolve(path="./org/model")

        assert result.name == "model"

    @pytest.mark.fast
    def test_tilde_path_not_treated_as_huggingface(self):
        # ~/org/model should NOT be treated as HuggingFace even if it doesn't exist
        # It should fail as a local path, not try to download from HF
        assert not PathResolution._is_hf_format("~/org/model")
        assert not PathResolution._is_hf_format("~/models/custom")

    @pytest.mark.fast
    def test_nonexistent_tilde_path_raises_local_error(self):
        # A tilde path that doesn't exist should raise FileNotFoundError
        # NOT try to download from HuggingFace
        with pytest.raises(FileNotFoundError) as exc_info:
            PathResolution.resolve(path="~/nonexistent/model")

        # Error should indicate it's a local path issue, not HF
        assert "Model not found" in str(exc_info.value)


class TestPathResolutionHuggingFace:
    @pytest.mark.fast
    @patch("huggingface_hub.snapshot_download")
    def test_huggingface_format_requires_explicit_download_when_not_cached(self, mock_download):
        with pytest.raises(FileNotFoundError) as exc_info:
            PathResolution.resolve(path="org/model")

        assert "will not download model files during generation" in str(exc_info.value)
        assert "mlxgen download --model org/model" in str(exc_info.value)
        mock_download.assert_not_called()

    @pytest.mark.fast
    @patch("huggingface_hub.snapshot_download")
    def test_bonsai_missing_cache_does_not_suggest_prepare(self, mock_download):
        with pytest.raises(FileNotFoundError) as exc_info:
            PathResolution.resolve(path="prism-ml/bonsai-image-ternary-4B-mlx-2bit")

        error = str(exc_info.value)
        assert "mlxgen download --model prism-ml/bonsai-image-ternary-4B-mlx-2bit" in error
        assert "already packed MLX artifacts" in error
        assert "mlxgen prepare" not in error
        mock_download.assert_not_called()

    @pytest.mark.fast
    @patch("huggingface_hub.snapshot_download")
    def test_ambient_env_does_not_enable_runtime_downloads(self, mock_download, monkeypatch):
        monkeypatch.setenv("MLX_GEN_ALLOW_DOWNLOAD", "1")

        with pytest.raises(FileNotFoundError) as exc_info:
            PathResolution.resolve(path="org/model")

        assert "will not download model files during generation" in str(exc_info.value)
        mock_download.assert_not_called()

    @pytest.mark.fast
    @patch("huggingface_hub.snapshot_download")
    def test_huggingface_format_downloads_when_explicitly_enabled(self, mock_download, tmp_path):
        mock_download.return_value = str(tmp_path / "cached")

        with allow_downloads():
            result = PathResolution.resolve(path="org/model")

        assert mock_download.call_count == 1
        call_kwargs = mock_download.call_args[1]
        assert "local_files_only" not in call_kwargs
        assert result == tmp_path / "cached"

    @pytest.mark.fast
    def test_huggingface_uses_cache_when_available(self, tmp_path):
        # Create a fake cached snapshot structure
        repo_cache = tmp_path / "models--org--model" / "snapshots" / "abc123"
        repo_cache.mkdir(parents=True)
        (repo_cache / "model.safetensors").touch()

        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path)):
            result = PathResolution.resolve(path="org/model")

        # Should return the cached path without calling snapshot_download
        assert result == repo_cache

    @pytest.mark.fast
    def test_huggingface_revision_selects_only_the_pinned_cached_snapshot(self, tmp_path):
        stale = tmp_path / "models--org--model" / "snapshots" / "stale"
        pinned = tmp_path / "models--org--model" / "snapshots" / "pinned"
        stale.mkdir(parents=True)
        pinned.mkdir(parents=True)
        (stale / "model.safetensors").touch()
        (pinned / "model.safetensors").touch()

        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path)):
            result = PathResolution.resolve(path="org/model", revision="pinned")

        assert result == pinned

    @pytest.mark.fast
    @patch("huggingface_hub.snapshot_download")
    def test_huggingface_download_passes_pinned_revision(self, mock_download, tmp_path):
        mock_download.return_value = str(tmp_path / "cached")

        with allow_downloads():
            PathResolution.resolve(path="org/model", revision="abc123")

        assert mock_download.call_args.kwargs["revision"] == "abc123"

    @pytest.mark.fast
    def test_huggingface_uses_complete_local_prepared_folder(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        prepared = tmp_path / "models" / "model"
        transformer = prepared / "transformer"
        transformer.mkdir(parents=True)
        (transformer / "0.safetensors").touch()
        (transformer / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "0.safetensors"}}))

        result = PathResolution.resolve(
            path="org/model",
            patterns=["transformer/*.safetensors", "transformer/*.json"],
        )

        assert result == prepared

    @pytest.mark.fast
    def test_huggingface_ignores_incomplete_local_prepared_folder(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        prepared = tmp_path / "models" / "model" / "transformer"
        prepared.mkdir(parents=True)
        (prepared / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "0.safetensors"}}))

        with pytest.raises(FileNotFoundError) as exc_info:
            PathResolution.resolve(
                path="org/model",
                patterns=["transformer/*.safetensors", "transformer/*.json"],
            )

        assert "will not download model files during generation" in str(exc_info.value)

    @pytest.mark.fast
    def test_huggingface_cached_sharded_snapshot_requires_all_index_shards(self, tmp_path):
        repo_cache = tmp_path / "models--org--model" / "snapshots" / "abc123"
        transformer = repo_cache / "transformer"
        transformer.mkdir(parents=True)
        (transformer / "model-00001-of-00002.safetensors").touch()
        (transformer / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors",
                    }
                }
            )
        )

        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path)):
            with pytest.raises(FileNotFoundError) as exc_info:
                PathResolution.resolve(path="org/model", patterns=["transformer/*.safetensors", "transformer/*.json"])

        assert "will not download model files during generation" in str(exc_info.value)

    @pytest.mark.fast
    def test_huggingface_cached_sharded_snapshot_accepts_complete_index_shards(self, tmp_path):
        repo_cache = tmp_path / "models--org--model" / "snapshots" / "abc123"
        transformer = repo_cache / "transformer"
        transformer.mkdir(parents=True)
        (transformer / "model-00001-of-00002.safetensors").touch()
        (transformer / "model-00002-of-00002.safetensors").touch()
        (transformer / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors",
                    }
                }
            )
        )

        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path)):
            result = PathResolution.resolve(
                path="org/model", patterns=["transformer/*.safetensors", "transformer/*.json"]
            )

        assert result == repo_cache

    @pytest.mark.fast
    def test_flux2_prepared_cache_does_not_require_root_tokenizer_sidecars(self, tmp_path):
        repo_cache = tmp_path / "models--org--flux.2-klein-9b-8bit" / "snapshots" / "abc123"
        for component in ("vae", "transformer", "text_encoder"):
            component_dir = repo_cache / component
            component_dir.mkdir(parents=True)
            (component_dir / "0.safetensors").touch()
            (component_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "0.safetensors"}})
            )

        tokenizer_dir = repo_cache / "tokenizer"
        tokenizer_dir.mkdir()
        (tokenizer_dir / "tokenizer.json").touch()
        (tokenizer_dir / "chat_template.jinja").touch()

        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path)):
            result = PathResolution.resolve(
                path="org/flux.2-klein-9b-8bit",
                patterns=Flux2KleinWeightDefinition.get_download_patterns(),
            )

        assert result == repo_cache

    @pytest.mark.fast
    @pytest.mark.parametrize(
        "repo_id",
        ["prism-ml/bonsai-image-binary-4B-mlx-1bit", "prism-ml/bonsai-image-ternary-4B-mlx-2bit"],
    )
    def test_bonsai_cache_with_the_published_file_layout_resolves(self, repo_id, tmp_path, monkeypatch):
        # The published repositories keep added_tokens.json and chat_template.jinja under tokenizer/ only.
        published_files = [
            "LICENSE",
            "NOTICE.md",
            "README.md",
            "manifest.json",
            "model_index.json",
            "scheduler/scheduler_config.json",
            "text_encoder-mlx-4bit/added_tokens.json",
            "text_encoder-mlx-4bit/config.json",
            "text_encoder-mlx-4bit/model.safetensors",
            "text_encoder-mlx-4bit/tokenizer.json",
            "tokenizer/added_tokens.json",
            "tokenizer/chat_template.jinja",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "transformer-packed-mflux/config.json",
            "transformer-packed-mflux/diffusion_pytorch_model.safetensors",
            "transformer-packed-mflux/quantization_config.json",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ]
        repo_cache = tmp_path / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "abc123"
        for name in published_files:
            (repo_cache / name).parent.mkdir(parents=True, exist_ok=True)
            (repo_cache / name).touch()
        (repo_cache / "text_encoder-mlx-4bit" / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model.safetensors"}})
        )
        # Away from any ./models/<repo-name> or ~/models/<repo-name> folder, which would resolve first.
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))

        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub")):
            result = PathResolution.resolve(path=repo_id, patterns=BonsaiImageWeightDefinition.get_download_patterns())

        assert result == repo_cache

    @pytest.mark.fast
    @pytest.mark.parametrize(
        "repo_id",
        ["prism-ml/bonsai-image-binary-4B-mlx-1bit", "prism-ml/bonsai-image-ternary-4B-mlx-2bit"],
    )
    def test_bonsai_cache_with_only_the_files_a_run_needs_resolves(self, repo_id, tmp_path, monkeypatch):
        # No run reads the license, its notice, the card or the manifest: they are fetched, never required.
        files_a_run_needs = [
            "scheduler/scheduler_config.json",
            "text_encoder-mlx-4bit/config.json",
            "text_encoder-mlx-4bit/model.safetensors",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "transformer-packed-mflux/config.json",
            "transformer-packed-mflux/diffusion_pytorch_model.safetensors",
            "transformer-packed-mflux/quantization_config.json",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ]
        repo_cache = tmp_path / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "abc123"
        for name in files_a_run_needs:
            (repo_cache / name).parent.mkdir(parents=True, exist_ok=True)
            (repo_cache / name).touch()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))
        required = BonsaiImageWeightDefinition.get_download_patterns()

        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub")):
            result = PathResolution.resolve(path=repo_id, patterns=required)

        assert result == repo_cache
        optional = BonsaiImageWeightDefinition.get_optional_download_patterns()
        assert set(optional) == {"LICENSE", "NOTICE.md", "README.md", "manifest.json"}
        assert not set(optional) & set(required)

    @pytest.mark.fast
    @patch("huggingface_hub.snapshot_download")
    def test_huggingface_passes_patterns(self, mock_download, tmp_path):
        mock_download.return_value = str(tmp_path / "cached")

        with allow_downloads():
            PathResolution.resolve(path="org/model", patterns=["*.bin", "*.json"])

        call_kwargs = mock_download.call_args[1]
        assert call_kwargs["allow_patterns"] == ["*.bin", "*.json"]


class TestPathResolutionError:
    @pytest.mark.fast
    def test_nonexistent_local_path_raises(self):
        with pytest.raises(FileNotFoundError) as exc_info:
            PathResolution.resolve(path="/nonexistent/path/to/model")

        assert "Model not found" in str(exc_info.value)
        assert "/nonexistent/path/to/model" in str(exc_info.value)

    @pytest.mark.fast
    def test_invalid_format_raises(self):
        with pytest.raises(FileNotFoundError) as exc_info:
            PathResolution.resolve(path="not-a-valid-path")

        assert "Model not found" in str(exc_info.value)

    @pytest.mark.fast
    def test_error_message_is_helpful(self):
        with pytest.raises(FileNotFoundError) as exc_info:
            PathResolution.resolve(path="/bad/path")

        error_msg = str(exc_info.value)
        assert "local path" in error_msg.lower()
        assert "org/model" in error_msg


class TestPathResolutionRules:
    @pytest.mark.fast
    def test_rules_are_checked_in_order(self, tmp_path):
        # Create a local path that also matches HuggingFace format
        model_dir = tmp_path / "org" / "model"
        model_dir.mkdir(parents=True)

        # Local should win because it's checked first
        result = PathResolution.resolve(path=str(model_dir))

        assert result == model_dir

    @pytest.mark.fast
    def test_relative_paths_are_local_not_huggingface(self):
        # ./org/model should NOT be treated as HuggingFace
        # It should fail because the local path doesn't exist
        with pytest.raises(FileNotFoundError):
            PathResolution.resolve(path="./org/model")

    @pytest.mark.fast
    def test_parent_relative_paths_are_local_not_huggingface(self):
        # ../org/model should NOT be treated as HuggingFace
        with pytest.raises(FileNotFoundError):
            PathResolution.resolve(path="../org/model")


class TestPathResolutionEmptyDirectory:
    @pytest.mark.fast
    def test_empty_directory_prints_warning(self, tmp_path, capsys):
        # Create an empty directory
        empty_model_dir = tmp_path / "empty-model"
        empty_model_dir.mkdir()

        result = PathResolution.resolve(path=str(empty_model_dir))

        # Should resolve (directory exists) but warn about missing files
        assert result == empty_model_dir
        captured = capsys.readouterr()
        assert "contains no files matching" in captured.out

    @pytest.mark.fast
    def test_directory_with_matching_files_no_warning(self, tmp_path, capsys):
        # Create a directory with matching files
        model_dir = tmp_path / "model-with-weights"
        model_dir.mkdir()
        (model_dir / "weights.safetensors").touch()

        result = PathResolution.resolve(path=str(model_dir))

        # Should resolve without warning
        assert result == model_dir
        captured = capsys.readouterr()
        assert "contains no files matching" not in captured.out

    @pytest.mark.fast
    def test_empty_directory_with_custom_patterns(self, tmp_path, capsys):
        # Create a directory with .bin file but looking for .json
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "weights.bin").touch()

        result = PathResolution.resolve(path=str(model_dir), patterns=["*.json"])

        # Should warn because no .json files found
        assert result == model_dir
        captured = capsys.readouterr()
        assert "contains no files matching" in captured.out
        assert "*.json" in captured.out
