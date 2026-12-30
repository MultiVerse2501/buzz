import os
from tempfile import mkdtemp

import pytest
from PyQt6.QtCore import QCommandLineParser, QUrl
from pytestqt.qtbot import QtBot

from buzz.cli import _add_transcription_tasks, parse_command_line
from buzz.transcriber.transcriber import TranscriptionOptions
from tests.audio import test_audio_path, test_multibyte_utf8_audio_path


def add_tasks(inputs, output_directory=""):
    tasks = []

    class App:
        def add_task(self, task, quit_on_complete):
            tasks.append(task)

    _add_transcription_tasks(
        App(), inputs, "", TranscriptionOptions(), set(), output_directory
    )
    return tasks


def test_relative_input_survives_working_directory_change(monkeypatch, tmp_path):
    monkeypatch.chdir(os.path.dirname(test_audio_path))
    url = "https://example.org/audio.mp3"
    inputs = [os.path.basename(test_audio_path), url]
    local, remote = add_tasks(inputs)

    monkeypatch.chdir(tmp_path)
    assert os.path.samefile(local.file_path, test_audio_path)
    assert local.file_transcription_options.file_paths == [local.file_path]
    assert remote.url == url
    assert remote.file_path is None


def test_file_url_input_is_stored_as_local_path(tmp_path):
    audio_path = tmp_path / "my audio ā.mp3"
    audio_path.touch()
    file_url = bytes(QUrl.fromLocalFile(str(audio_path)).toEncoded()).decode()
    assert "%20" in file_url

    [task] = add_tasks([file_url])

    assert os.path.samefile(task.file_path, audio_path)
    assert task.file_transcription_options.file_paths == [task.file_path]
    assert task.url is None


def test_relative_output_directory_is_stored_as_absolute(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    [task] = add_tasks([test_audio_path], "subtitles")
    assert task.output_directory == os.path.join(os.getcwd(), "subtitles")

    # No folder given means exporting next to the source file
    [task] = add_tasks([test_audio_path])
    assert task.output_directory is None


class TestCLI:
    # A batch of more than one file also covers the single file case. The app
    # closes its database when the CLI run finishes, so only one CLI test can
    # run per pytest process.
    @pytest.mark.parametrize(
        "qapp_args",
        [
            pytest.param(
                [
                    "main.py",
                    "add",
                    "--task",
                    "transcribe",
                    "--model-size",
                    "tiny",
                    "--output-directory",
                    mkdtemp(),
                    "--txt",
                    test_audio_path,
                    test_multibyte_utf8_audio_path,
                ],
            )
        ],
        indirect=True,
    )
    def test_cli_multiple_files(self, qapp, qapp_args, qtbot: QtBot):
        """Every file in a batch must be transcribed, not just the first one.
        """
        output_directory = qapp_args[7]

        parse_command_line(qapp)

        def all_outputs_exist():
            outputs = [
                file for file in os.listdir(output_directory) if file.endswith(".txt")
            ]
            assert len(outputs) == 2

        qtbot.wait_until(all_outputs_exist, timeout=5 * 60 * 1000)


def test_whisper_npu_cli_type_maps_to_model_type():
    from buzz.cli import CommandLineModelType
    from buzz.model_loader import ModelType

    # The CLI bridge is name-based; the NPU member must round-trip.
    assert ModelType[CommandLineModelType.WHISPER_NPU.name] is ModelType.WHISPER_NPU
    assert CommandLineModelType("whispernpu") is CommandLineModelType.WHISPER_NPU


class TestAvailableModelTypes:
    """The CLI offers the engines the GUI offers (ModelType.is_available())
    and defaults to the app's default engine, so `buzz add` without
    --model-type never selects an engine that cannot run here."""

    @pytest.fixture(autouse=True)
    def available_engines(self, monkeypatch):
        from buzz.model_loader import ModelType

        def set_available(*names: str) -> None:
            monkeypatch.setattr(
                ModelType, "is_available", lambda self: self.name in names
            )

        return set_available

    def test_offers_the_same_engines_as_the_gui(self, available_engines):
        from buzz import cli

        available_engines("HUGGING_FACE", "WHISPER_CPP", "WHISPER_NPU")

        # In CommandLineModelType's own order, whisper (first member) left out.
        assert cli.available_model_types() == [
            cli.CommandLineModelType.WHISPER_CPP,
            cli.CommandLineModelType.HUGGING_FACE,
            cli.CommandLineModelType.WHISPER_NPU,
        ]

    def test_excludes_engines_that_cannot_run_here(self, available_engines):
        from buzz import cli

        available_engines("WHISPER_CPP", "WHISPER_NPU")

        assert cli.CommandLineModelType.WHISPER not in cli.available_model_types()
        assert cli.CommandLineModelType.FASTER_WHISPER not in cli.available_model_types()

    def test_default_is_the_app_default_engine(self, available_engines):
        from buzz import cli

        available_engines("WHISPER_CPP", "WHISPER_NPU")

        assert cli.default_model_type() is cli.CommandLineModelType.WHISPER_NPU

    def test_default_falls_back_to_the_first_available_engine(self, available_engines):
        from buzz import cli

        available_engines("HUGGING_FACE", "WHISPER_CPP")

        assert cli.default_model_type() is cli.CommandLineModelType.WHISPER_CPP

    def test_default_is_always_an_offered_engine(self, available_engines):
        from buzz import cli

        available_engines("HUGGING_FACE", "WHISPER_CPP", "WHISPER_NPU")

        assert cli.default_model_type() in cli.available_model_types()

    def test_help_lists_the_offered_engines_and_the_default(self, available_engines):
        from buzz import cli

        available_engines("HUGGING_FACE", "WHISPER_CPP", "WHISPER_NPU")
        parser = QCommandLineParser()
        cli._add_command_options(parser)
        # Qt wraps the description; re-join the --model-type entry (the entry
        # ends where the next option, --model-size, begins).
        lines = parser.helpText().splitlines()
        start = next(
            i for i, line in enumerate(lines)
            if line.lstrip().startswith("-m, --model-type")
        )
        end = next(
            i for i in range(start + 1, len(lines))
            if lines[i].lstrip().startswith("-s, --model-size")
        )
        description = " ".join(line.strip() for line in lines[start:end])

        assert "Allowed: whispercpp, huggingface, whispernpu." in description
        assert "fasterwhisper" not in description
        assert "Default: whispernpu." in description

    def test_an_unavailable_engine_is_rejected_before_any_download(
        self, available_engines, monkeypatch, qapp
    ):
        from buzz import cli

        available_engines("HUGGING_FACE", "WHISPER_CPP", "WHISPER_NPU")
        resolved = []
        monkeypatch.setattr(
            cli, "_resolve_model",
            lambda *args, **kwargs: resolved.append(args) or ("", None),
        )
        # _handle_add_command reads the arguments through parser.process(app);
        # the session qapp is real, so parse the wanted argv in its place.
        monkeypatch.setattr(
            QCommandLineParser, "process",
            lambda self, app: self.parse(
                ["buzz", "add", "--model-type", "whisper", "file.wav"]
            ),
        )

        with pytest.raises(cli.CommandLineError, match="not available on this machine"):
            cli._handle_add_command(qapp, QCommandLineParser())

        assert resolved == []


def test_the_default_engine_is_available_on_this_machine():
    from buzz import cli
    from buzz.model_loader import ModelType

    assert ModelType[cli.default_model_type().name].is_available()
