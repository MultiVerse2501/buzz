"""The fork's diarizer default: Nemotron-3 where the NPU diarizers run, so a
new speaker-identification starts on the NPU model that needs no download
from NVIDIA and gives the lowest diarization error of the three."""

import uuid
from types import SimpleNamespace

from PyQt6.QtCore import QSettings

from buzz import metadata_cache
from buzz.widgets.preferences_dialog.models.folder_watch_preferences import (
    FolderWatchPreferences,
)
from buzz.widgets.transcriber.speaker_identification_options_widget import (
    SpeakerIdentificationOptions,
    SpeakerIdentificationOptionsWidget,
)
from buzz.widgets.transcription_viewer.speaker_identification_widget import (
    IdentificationWorker,
    SpeakerIdentificationWidget,
)


def make_settings(tmp_path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def on_snapdragon(monkeypatch) -> None:
    monkeypatch.setenv("BUZZ_DIARIZER_NPU", "1")
    monkeypatch.setattr("buzz.npu_capability.detected_chipset", lambda: "x2-elite")


def test_options_default_to_nemotron_on_a_snapdragon(monkeypatch):
    on_snapdragon(monkeypatch)

    options = SpeakerIdentificationOptions()

    assert options.speaker_diarizer == "nemotron"


def test_options_widget_starts_on_nemotron_with_the_speaker_count_off(
    qtbot, monkeypatch
):
    on_snapdragon(monkeypatch)
    widget = SpeakerIdentificationOptionsWidget(SpeakerIdentificationOptions())
    qtbot.add_widget(widget)
    widget.identify_speakers_checkbox.setChecked(True)

    assert widget.diarizer_combo_box.currentData() == "nemotron"
    assert not widget.speaker_count_combo_box.isEnabled()

    widget.diarizer_combo_box.setCurrentIndex(widget.diarizer_combo_box.findData("msdd"))
    assert widget.speaker_count_combo_box.isEnabled()


def test_folder_watch_keeps_a_saved_nemotron_choice(tmp_path):
    settings = make_settings(tmp_path)
    settings.setValue("speaker_diarizer", "nemotron")
    settings.sync()

    preferences = FolderWatchPreferences.load(make_settings(tmp_path))

    assert preferences.speaker_diarizer == "nemotron"


def test_identification_worker_defaults_to_nemotron_on_a_snapdragon(monkeypatch):
    on_snapdragon(monkeypatch)

    assert IdentificationWorker(None, None).diarizer == "nemotron"


def test_viewer_starts_on_nemotron_with_the_speaker_count_off(qtbot, monkeypatch):
    on_snapdragon(monkeypatch)
    widget = SpeakerIdentificationWidget(SimpleNamespace(id=uuid.uuid4(), file=""), None)
    qtbot.add_widget(widget)

    assert widget._selected_diarizer() == "nemotron"
    assert not widget.speaker_count_combo.isEnabled()
    assert not hasattr(widget, "sortformer_v21_radio")

    widget.msdd_radio.setChecked(True)
    assert widget.speaker_count_combo.isEnabled()
    widget.close()


def test_viewer_restores_the_diarizer_of_a_previous_msdd_run(
    qtbot, monkeypatch, metadata_dir
):
    """MSDD is no longer pre-selected on a Snapdragon, so a saved MSDD run has
    to select its own radio, or re-running would silently use Nemotron-3."""
    on_snapdragon(monkeypatch)
    transcription = SimpleNamespace(id=uuid.uuid4(), file="")
    metadata_cache.save_metadata(
        transcription.id,
        metadata_cache.SPEAKER_IDENTIFICATION,
        {
            "diarizer": "msdd",
            "num_speakers": 3,
            "sentences": [
                {"speaker": "Speaker 0", "start_time": 0, "end_time": 1000, "text": "Hi."},
            ],
        },
    )
    widget = SpeakerIdentificationWidget(transcription, None)
    qtbot.add_widget(widget)

    assert widget._selected_diarizer() == "msdd"
    assert widget.speaker_count_combo.isEnabled()
    assert widget.speaker_count_combo.currentData() == 3
    widget.close()
