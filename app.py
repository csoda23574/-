from __future__ import annotations

import os
import json
import re
import sys
import time
import uuid
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QSlider,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from audio_utils import encode_pcm_to_mp3, ensure_dir, merge_pcm_segments
from recorder import RecorderEngine

APP_VERSION = "v0.6"


@dataclass
class Segment:
    segment_id: str
    title: str
    file_path: str
    pcm: np.ndarray
    sample_rate: int
    duration_ms: int
    transcript: str
    pcm_cache_path: str


class SegmentItemWidget(QWidget):
    delete_requested = Signal(str)
    play_requested = Signal(str)
    playback_error = Signal(str)
    duplicate_requested = Signal(str)

    def __init__(self, segment: Segment, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.segment = segment
        self.is_playing = False
        self.play_started_monotonic: float | None = None
        self.play_start_position_ms = 0
        self.seek_was_playing = False

        self.playback_timer = QTimer(self)
        self.playback_timer.setInterval(100)
        self.playback_timer.timeout.connect(self.on_playback_tick)

        self.play_button = QPushButton("재생")
        self.rewind_button = QPushButton("⏪ 5초")
        self.forward_button = QPushButton("5초 ⏩")
        self.delete_button = QPushButton("삭제")
        self.duplicate_button = QPushButton("복제")

        self.title_label = QLabel(segment.title)
        self.transcript_label = QLabel(segment.transcript if segment.transcript else "(대본 없음)")
        self.transcript_label.setWordWrap(True)
        self.time_label = QLabel(f"00:00 / {self._to_mmss(self.segment.duration_ms)}")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(self.segment.duration_ms, 0))

        header = QHBoxLayout()
        header.addWidget(self.title_label)
        header.addStretch(1)
        header.addWidget(self.duplicate_button)
        header.addWidget(self.delete_button)

        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.rewind_button)
        controls.addWidget(self.forward_button)
        controls.addWidget(self.time_label)

        layout = QVBoxLayout(self)
        layout.addLayout(header)
        layout.addWidget(self.transcript_label)
        layout.addWidget(self.slider)
        layout.addLayout(controls)

        self.setObjectName("segmentCard")

        self.play_button.clicked.connect(self.toggle_play)
        self.rewind_button.clicked.connect(lambda: self.shift_position(-5000))
        self.forward_button.clicked.connect(lambda: self.shift_position(5000))
        self.delete_button.clicked.connect(lambda: self.delete_requested.emit(self.segment.segment_id))
        self.duplicate_button.clicked.connect(lambda: self.duplicate_requested.emit(self.segment.segment_id))
        self.slider.sliderPressed.connect(self.on_slider_pressed)
        self.slider.sliderReleased.connect(self.on_slider_released)
        self.slider.valueChanged.connect(self.on_slider_value_changed)

    @staticmethod
    def _to_mmss(ms: int) -> str:
        total_sec = max(ms // 1000, 0)
        minutes = total_sec // 60
        seconds = total_sec % 60
        return f"{minutes:02d}:{seconds:02d}"

    def toggle_play(self) -> None:
        if self.is_playing:
            self.pause()
            return

        self.play_requested.emit(self.segment.segment_id)
        self.start_playback_from(self.slider.value())

    def start_playback_from(self, from_ms: int) -> None:
        if self.segment.duration_ms <= 0:
            return

        start_ms = max(min(from_ms, self.segment.duration_ms), 0)
        if start_ms >= self.segment.duration_ms:
            start_ms = 0

        start_sample = int((start_ms / 1000) * self.segment.sample_rate)
        playback_pcm = self.segment.pcm[start_sample:]
        if playback_pcm.size == 0:
            return

        try:
            sd.play(playback_pcm, samplerate=self.segment.sample_rate, blocking=False)
        except Exception as exc:
            self.playback_error.emit(f"재생 실패: {exc}")
            self.is_playing = False
            self.play_started_monotonic = None
            self.playback_timer.stop()
            self.play_button.setText("재생")
            return
        self.is_playing = True
        self.play_started_monotonic = time.monotonic()
        self.play_start_position_ms = start_ms
        self.playback_timer.start()
        self.play_button.setText("일시정지")
        self.set_position_ui(start_ms)

    def pause(self) -> None:
        if not self.is_playing:
            return

        position_ms = self.current_position_ms()
        sd.stop()
        self.is_playing = False
        self.play_started_monotonic = None
        self.playback_timer.stop()
        self.play_button.setText("재생")
        self.set_position_ui(position_ms)

    def stop_playback_finished(self) -> None:
        sd.stop()
        self.is_playing = False
        self.play_started_monotonic = None
        self.playback_timer.stop()
        self.play_button.setText("재생")
        self.set_position_ui(self.segment.duration_ms)

    def current_position_ms(self) -> int:
        if not self.is_playing or self.play_started_monotonic is None:
            return self.slider.value()

        elapsed_ms = int((time.monotonic() - self.play_started_monotonic) * 1000)
        return min(self.play_start_position_ms + elapsed_ms, self.segment.duration_ms)

    def on_playback_tick(self) -> None:
        position_ms = self.current_position_ms()
        self.set_position_ui(position_ms)
        if position_ms >= self.segment.duration_ms:
            self.stop_playback_finished()

    def shift_position(self, delta_ms: int) -> None:
        current = self.current_position_ms()
        target = max(current + delta_ms, 0)
        target = min(target, self.segment.duration_ms)
        was_playing = self.is_playing
        if was_playing:
            self.pause()
        self.set_position_ui(target)
        if was_playing:
            self.play_requested.emit(self.segment.segment_id)
            self.start_playback_from(target)

    def on_slider_pressed(self) -> None:
        self.seek_was_playing = self.is_playing
        if self.is_playing:
            self.pause()

    def on_slider_released(self) -> None:
        target = self.slider.value()
        self.set_position_ui(target)
        if self.seek_was_playing:
            self.play_requested.emit(self.segment.segment_id)
            self.start_playback_from(target)
        self.seek_was_playing = False

    def on_slider_value_changed(self, value: int) -> None:
        if not self.is_playing:
            self.time_label.setText(f"{self._to_mmss(value)} / {self._to_mmss(self.segment.duration_ms)}")

    def set_position_ui(self, position_ms: int) -> None:
        bounded = max(min(position_ms, self.segment.duration_ms), 0)
        if self.slider.value() != bounded:
            self.slider.blockSignals(True)
            self.slider.setValue(bounded)
            self.slider.blockSignals(False)
        self.time_label.setText(f"{self._to_mmss(bounded)} / {self._to_mmss(self.segment.duration_ms)}")


class SegmentListWidget(QListWidget):
    order_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.setSpacing(8)

    def dropEvent(self, event) -> None:
        super().dropEvent(event)
        self.order_changed.emit()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Toss 스타일 문장 단위 녹음기 {APP_VERSION}")
        self.resize(980, 720)

        if getattr(sys, "frozen", False):
            self.base_dir = os.path.dirname(sys.executable)
        else:
            self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.sessions_root_dir = os.path.join(self.base_dir, "recording_sessions")
        ensure_dir(self.sessions_root_dir)

        self.current_session_id: str | None = None
        self.current_session_dir: str | None = None
        self.segment_dir: str | None = None
        self.output_dir: str | None = None

        self.recorder = RecorderEngine(sample_rate=44100, channels=1)
        self.recorder.state_changed.connect(self.on_recorder_state_changed)
        self.recorder.error_occurred.connect(self.show_error)

        self.segments: list[Segment] = []
        self.deleted_stack: list[tuple[Segment, int]] = []
        self.script_sentences: list[str] = []
        self.current_script_index = 0

        self.record_elapsed_total_ms = 0
        self.record_started_monotonic: float | None = None
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.setInterval(200)
        self.elapsed_timer.timeout.connect(self.update_record_elapsed_label)

        self.status_label = QLabel("대기 중")
        self.record_elapsed_label = QLabel("녹음 시간: 00:00")
        self.stats_label = QLabel("파트 0개 · 총 길이 00:00")
        self.path_label = QLabel("자동 누적 파일: (세션 시작 전)")
        self.session_label = QLabel("세션: (없음)")
        self.script_status_label = QLabel("대본 문장 0개")
        self.current_sentence_label = QLabel("현재 문장: (없음)")

        self.record_button = QPushButton("녹음 시작")
        self.pause_button = QPushButton("일시정지")
        self.stop_button = QPushButton("녹음 중지(저장)")
        self.merge_button = QPushButton("병합")
        self.undo_button = QPushButton("삭제 되돌리기")
        self.new_session_button = QPushButton("새 세션")
        self.load_session_button = QPushButton("세션 불러오기")
        self.open_session_button = QPushButton("세션 폴더 열기")
        self.load_script_button = QPushButton("대본 파일 열기")
        self.split_script_button = QPushButton("문장 분할")
        self.prev_sentence_button = QPushButton("이전 문장")
        self.next_sentence_button = QPushButton("다음 문장")
        self.script_editor = QTextEdit()
        self.script_editor.setPlaceholderText("여기에 긴 대본을 붙여넣고 '문장 분할'을 누르세요.")
        self.script_editor.setMinimumHeight(120)

        self.record_button.setObjectName("primaryButton")
        self.merge_button.setObjectName("primaryButton")
        self.stop_button.setObjectName("dangerButton")
        self.pause_button.setObjectName("secondaryButton")
        self.undo_button.setObjectName("secondaryButton")
        self.new_session_button.setObjectName("secondaryButton")
        self.load_session_button.setObjectName("secondaryButton")
        self.open_session_button.setObjectName("secondaryButton")
        self.load_script_button.setObjectName("secondaryButton")
        self.split_script_button.setObjectName("secondaryButton")
        self.prev_sentence_button.setObjectName("secondaryButton")
        self.next_sentence_button.setObjectName("secondaryButton")

        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.undo_button.setEnabled(False)
        self.prev_sentence_button.setEnabled(False)
        self.next_sentence_button.setEnabled(False)

        self.segment_list = SegmentListWidget()
        self.segment_list.order_changed.connect(self.sync_segments_from_ui)

        self._init_ui()
        self._apply_styles()
        self._connect_actions()
        self.update_script_status()
        self.update_stats_label()

    def _init_ui(self) -> None:
        toolbar = QToolBar("Main")
        toolbar.setMovable(False)
        toolbar.addWidget(QLabel(f"  Toss Voice Stitch {APP_VERSION}  "))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

        container = QWidget()
        root = QVBoxLayout(container)

        top_card = QFrame()
        top_card.setObjectName("topCard")
        top_layout = QVBoxLayout(top_card)

        title = QLabel("긴 대본을 한 문장씩 녹음하고 이어붙이기")
        title.setObjectName("titleLabel")

        script_controls = QHBoxLayout()
        script_controls.addWidget(self.load_script_button)
        script_controls.addWidget(self.split_script_button)
        script_controls.addWidget(self.prev_sentence_button)
        script_controls.addWidget(self.next_sentence_button)

        session_controls = QHBoxLayout()
        session_controls.addWidget(self.new_session_button)
        session_controls.addWidget(self.load_session_button)
        session_controls.addWidget(self.open_session_button)

        controls = QHBoxLayout()
        controls.addWidget(self.record_button)
        controls.addWidget(self.pause_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.merge_button)
        controls.addWidget(self.undo_button)

        top_layout.addWidget(title)
        top_layout.addWidget(self.status_label)
        top_layout.addWidget(self.record_elapsed_label)
        top_layout.addWidget(self.stats_label)
        top_layout.addWidget(self.session_label)
        top_layout.addWidget(self.path_label)
        top_layout.addWidget(self.script_status_label)
        top_layout.addWidget(self.current_sentence_label)
        top_layout.addWidget(self.script_editor)
        top_layout.addLayout(script_controls)
        top_layout.addLayout(session_controls)
        top_layout.addLayout(controls)

        list_title = QLabel("녹음 파트 목록 (드래그 앤 드롭으로 순서 변경)")
        list_title.setObjectName("subtitleLabel")

        root.addWidget(top_card)
        root.addWidget(list_title)
        root.addWidget(self.segment_list, 1)

        self.setCentralWidget(container)
        self.setStatusBar(QStatusBar())

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background: #F4F6FA; }
            QToolBar { background: #FFFFFF; border: none; padding: 10px; spacing: 8px; }
            QLabel { color: #1F2A37; font-size: 13px; }
            QLabel#titleLabel { font-size: 20px; font-weight: 700; color: #111827; }
            QLabel#subtitleLabel { font-size: 15px; font-weight: 600; margin: 8px 2px; }
            QFrame#topCard {
                background: #FFFFFF;
                border: 1px solid #E5E7EB;
                border-radius: 14px;
                padding: 10px;
            }
            QWidget#segmentCard {
                background: #FFFFFF;
                border: 1px solid #E5E7EB;
                border-radius: 12px;
                padding: 8px;
            }
            QPushButton {
                background: #3182F6;
                color: white;
                border: none;
                border-radius: 10px;
                padding: 8px 14px;
                font-weight: 600;
                min-height: 34px;
            }
            QPushButton#secondaryButton {
                background: #E8F1FF;
                color: #1D4ED8;
            }
            QPushButton#dangerButton {
                background: #EF4444;
                color: #FFFFFF;
            }
            QPushButton#primaryButton {
                background: #2563EB;
                color: #FFFFFF;
            }
            QPushButton:disabled {
                background: #9CA3AF;
                color: #F3F4F6;
            }
            QTextEdit {
                background: #F9FAFB;
                border: 1px solid #D1D5DB;
                border-radius: 10px;
                padding: 10px;
                font-size: 13px;
                color: #111827;
            }
            QListWidget {
                border: 1px solid #E5E7EB;
                border-radius: 14px;
                background: #F9FAFB;
                padding: 10px;
            }
            QSlider::groove:horizontal {
                border: none;
                height: 6px;
                background: #D1D5DB;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #3182F6;
                border: none;
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }
            """
        )

    def _connect_actions(self) -> None:
        self.record_button.clicked.connect(self.start_recording)
        self.pause_button.clicked.connect(self.toggle_pause)
        self.stop_button.clicked.connect(self.stop_recording)
        self.merge_button.clicked.connect(self.merge_all_segments)
        self.undo_button.clicked.connect(self.undo_delete)
        self.new_session_button.clicked.connect(self.start_new_session)
        self.load_session_button.clicked.connect(self.load_session_dialog)
        self.open_session_button.clicked.connect(self.open_session_folder)
        self.load_script_button.clicked.connect(self.load_script_file)
        self.split_script_button.clicked.connect(self.split_script_sentences)
        self.prev_sentence_button.clicked.connect(self.move_prev_sentence)
        self.next_sentence_button.clicked.connect(self.move_next_sentence)

    def start_new_session(self) -> None:
        if self.recorder.is_recording:
            self.show_error("녹음 중에는 새 세션을 시작할 수 없습니다.")
            return

        self.pause_other_players("")
        self.segments = []
        self.deleted_stack.clear()
        self.record_elapsed_total_ms = 0
        self.record_started_monotonic = None
        self.record_elapsed_label.setText("녹음 시간: 00:00")
        self.undo_button.setEnabled(False)
        self.segment_list.clear()
        self.create_new_session()
        self.update_stats_label()
        self.persist_session_metadata()
        self.status_label.setText("새 세션 준비 완료")

    def open_session_folder(self) -> None:
        if self.current_session_dir is None or not os.path.isdir(self.current_session_dir):
            self.show_error("열 수 있는 세션 폴더가 없습니다.")
            return
        os.startfile(self.current_session_dir)

    def load_session_dialog(self) -> None:
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "세션 폴더 선택",
            self.sessions_root_dir,
        )
        if not folder_path:
            return
        self.load_session_from_folder(folder_path)

    def load_session_from_folder(self, session_folder: str) -> None:
        metadata_path = os.path.join(session_folder, "session_metadata.json")
        if not os.path.exists(metadata_path):
            self.show_error("선택한 폴더에 session_metadata.json 파일이 없습니다.")
            return

        try:
            with open(metadata_path, "r", encoding="utf-8") as meta_file:
                payload = json.load(meta_file)
        except Exception as exc:
            self.show_error(f"세션 메타데이터를 읽을 수 없습니다: {exc}")
            return

        segments_payload = payload.get("segments", [])
        loaded_segments: list[Segment] = []
        skipped_count = 0

        for index, item in enumerate(segments_payload, start=1):
            cache_path = self._resolve_session_path(session_folder, item.get("pcm_cache_path", ""))
            file_path = self._resolve_session_path(session_folder, item.get("file_path", ""))

            if not cache_path or not os.path.exists(cache_path):
                skipped_count += 1
                continue

            try:
                pcm, sample_rate = self._load_pcm_cache(cache_path)
            except Exception:
                skipped_count += 1
                continue

            duration_ms = int((len(pcm) / sample_rate) * 1000) if pcm.size else 0
            loaded_segments.append(
                Segment(
                    segment_id=item.get("segment_id", str(uuid.uuid4())),
                    title=item.get("title", f"문장 {index}"),
                    file_path=file_path if file_path else "",
                    pcm=pcm,
                    sample_rate=sample_rate,
                    duration_ms=duration_ms,
                    transcript=item.get("transcript", ""),
                    pcm_cache_path=cache_path,
                )
            )

        self.pause_other_players("")
        self.segments = loaded_segments
        self.deleted_stack.clear()
        self.undo_button.setEnabled(False)
        self.segment_list.clear()

        self.current_session_dir = session_folder
        self.current_session_id = payload.get("session_id") or os.path.basename(session_folder)
        self.segment_dir = os.path.join(session_folder, "segments")
        self.output_dir = os.path.join(session_folder, "output")
        ensure_dir(self.segment_dir)
        ensure_dir(self.output_dir)
        self.session_label.setText(f"세션: {self.current_session_id}")

        for segment in self.segments:
            self.add_segment_item(segment)

        self.script_sentences = payload.get("script_sentences", [])
        self.current_script_index = min(payload.get("current_script_index", 0), max(len(self.script_sentences) - 1, 0))
        self.script_editor.setPlainText("\n".join(self.script_sentences))
        self.refresh_segment_titles()
        self.update_script_status()
        self.update_stats_label()
        self.rebuild_continuous_master()
        self.persist_session_metadata()

        loaded_count = len(self.segments)
        if skipped_count > 0:
            self.statusBar().showMessage(f"세션 복원: {loaded_count}개 로드, {skipped_count}개 스킵", 5000)
        else:
            self.statusBar().showMessage(f"세션 복원 완료: {loaded_count}개 로드", 4000)

    @staticmethod
    def _resolve_session_path(session_folder: str, stored_path: str) -> str:
        if not stored_path:
            return ""
        if os.path.isabs(stored_path):
            return stored_path
        return os.path.normpath(os.path.join(session_folder, stored_path))

    @staticmethod
    def _load_pcm_cache(cache_path: str) -> tuple[np.ndarray, int]:
        with np.load(cache_path) as data:
            pcm = data["pcm"].astype(np.int16)
            sample_rate = int(data["sample_rate"])
            return pcm, sample_rate

    @staticmethod
    def _save_pcm_cache(cache_path: str, pcm: np.ndarray, sample_rate: int) -> None:
        np.savez_compressed(cache_path, pcm=pcm.astype(np.int16), sample_rate=sample_rate)

    def load_script_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "대본 파일 열기",
            self.base_dir,
            "Text Files (*.txt);;All Files (*.*)",
        )
        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8") as script_file:
                self.script_editor.setPlainText(script_file.read())
            self.split_script_sentences()
        except Exception as exc:
            self.show_error(f"대본 파일을 읽을 수 없습니다: {exc}")

    def split_script_sentences(self) -> None:
        raw_text = self.script_editor.toPlainText().strip()
        if not raw_text:
            self.script_sentences = []
            self.current_script_index = 0
            self.update_script_status()
            return

        chunks = re.split(r"(?<=[.!?。！？])\s+|\n+", raw_text)
        self.script_sentences = [chunk.strip() for chunk in chunks if chunk.strip()]
        self.current_script_index = 0
        self.update_script_status()

    def move_prev_sentence(self) -> None:
        if not self.script_sentences:
            return
        self.current_script_index = max(self.current_script_index - 1, 0)
        self.update_script_status()

    def move_next_sentence(self) -> None:
        if not self.script_sentences:
            return
        self.current_script_index = min(self.current_script_index + 1, len(self.script_sentences) - 1)
        self.update_script_status()

    def current_script_sentence(self) -> str:
        if not self.script_sentences:
            return ""
        if self.current_script_index < 0 or self.current_script_index >= len(self.script_sentences):
            return ""
        return self.script_sentences[self.current_script_index]

    def update_script_status(self) -> None:
        count = len(self.script_sentences)
        self.script_status_label.setText(f"대본 문장 {count}개")
        self.prev_sentence_button.setEnabled(count > 0)
        self.next_sentence_button.setEnabled(count > 0)
        sentence = self.current_script_sentence()
        if sentence:
            self.current_sentence_label.setText(
                f"현재 문장 ({self.current_script_index + 1}/{count}): {sentence}"
            )
        else:
            self.current_sentence_label.setText("현재 문장: (없음)")

    def update_stats_label(self) -> None:
        total_ms = sum(segment.duration_ms for segment in self.segments)
        self.stats_label.setText(f"파트 {len(self.segments)}개 · 총 길이 {self._to_mmss(total_ms)}")

    def persist_session_metadata(self) -> None:
        if self.current_session_dir is None:
            return

        metadata_path = os.path.join(self.current_session_dir, "session_metadata.json")
        payload = {
            "session_id": self.current_session_id,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "segment_count": len(self.segments),
            "total_duration_ms": sum(segment.duration_ms for segment in self.segments),
            "current_script_index": self.current_script_index,
            "script_sentences": self.script_sentences,
            "segments": [
                {
                    "segment_id": segment.segment_id,
                    "title": segment.title,
                    "transcript": segment.transcript,
                    "file_path": self._to_session_relative_path(segment.file_path),
                    "pcm_cache_path": self._to_session_relative_path(segment.pcm_cache_path),
                    "duration_ms": segment.duration_ms,
                }
                for segment in self.segments
            ],
        }
        try:
            with open(metadata_path, "w", encoding="utf-8") as meta_file:
                json.dump(payload, meta_file, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _to_session_relative_path(self, path: str) -> str:
        if not path:
            return ""
        if self.current_session_dir is None:
            return path
        try:
            return os.path.relpath(path, self.current_session_dir)
        except ValueError:
            return path

    def start_recording(self) -> None:
        if self.recorder.is_recording:
            self.status_label.setText("이미 녹음 중입니다.")
            return

        if self.current_session_id is None:
            self.create_new_session()

        self.recorder.start()
        if self.recorder.is_recording:
            self.record_elapsed_total_ms = 0
            self.record_started_monotonic = time.monotonic()
            self.update_record_elapsed_label()
            if not self.elapsed_timer.isActive():
                self.elapsed_timer.start()
            self.status_label.setText("녹음 중")

    def create_new_session(self) -> None:
        session_timestamp = time.strftime("%Y%m%d_%H%M%S")
        session_short_id = uuid.uuid4().hex[:8]
        session_id = f"session_{session_timestamp}_{session_short_id}"

        session_dir = os.path.join(self.sessions_root_dir, session_id)
        segment_dir = os.path.join(session_dir, "segments")
        output_dir = os.path.join(session_dir, "output")

        ensure_dir(segment_dir)
        ensure_dir(output_dir)

        self.current_session_id = session_id
        self.current_session_dir = session_dir
        self.segment_dir = segment_dir
        self.output_dir = output_dir
        self.session_label.setText(f"세션: {session_id}")
        self.path_label.setText(f"자동 누적 파일: recording_sessions/{session_id}/output/continuous_master.mp3")
        self.persist_session_metadata()

    def toggle_pause(self) -> None:
        if not self.recorder.is_recording:
            return
        self.recorder.toggle_pause()

    def stop_recording(self) -> None:
        if not self.recorder.is_recording:
            self.status_label.setText("중지할 녹음이 없습니다.")
            return

        pcm = self.recorder.stop()
        if pcm.size == 0:
            self.status_label.setText("녹음 데이터가 비어 있어 저장하지 않았습니다.")
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        segment_id = str(uuid.uuid4())
        base_name = f"segment_{timestamp}_{segment_id[:6]}"
        file_name = f"{base_name}.mp3"
        cache_name = f"{base_name}.npz"
        if self.segment_dir is None:
            self.create_new_session()
        if self.segment_dir is None:
            self.show_error("세션 폴더를 준비하지 못했습니다.")
            return

        file_path = os.path.join(self.segment_dir, file_name)
        cache_path = os.path.join(self.segment_dir, cache_name)

        try:
            encode_pcm_to_mp3(pcm, self.recorder.sample_rate, file_path)
            self._save_pcm_cache(cache_path, pcm, self.recorder.sample_rate)
        except Exception as exc:
            self.show_error(f"오디오 저장 실패: {exc}")
            return

        duration_ms = int((len(pcm) / self.recorder.sample_rate) * 1000)
        transcript = self.current_script_sentence()
        title = f"문장 {len(self.segments) + 1}"
        if transcript:
            title = f"문장 {len(self.segments) + 1}"
        segment = Segment(
            segment_id=segment_id,
            title=title,
            file_path=file_path,
            pcm=pcm,
            sample_rate=self.recorder.sample_rate,
            duration_ms=duration_ms,
            transcript=transcript,
            pcm_cache_path=cache_path,
        )

        self.segments.append(segment)
        self.add_segment_item(segment)
        self.rebuild_continuous_master()
        self.update_stats_label()
        self.persist_session_metadata()

        if self.script_sentences and self.current_script_index < len(self.script_sentences) - 1:
            self.current_script_index += 1
            self.update_script_status()

        self.status_label.setText(f"저장 완료: {os.path.basename(file_path)}")
        self.statusBar().showMessage("녹음 파트가 추가되었습니다.", 2500)

    def add_segment_item(self, segment: Segment, row: int | None = None) -> None:
        item = QListWidgetItem()
        widget = SegmentItemWidget(segment)
        widget.delete_requested.connect(self.delete_segment)
        widget.play_requested.connect(self.pause_other_players)
        widget.playback_error.connect(self.show_error)
        widget.duplicate_requested.connect(self.duplicate_segment)

        item.setSizeHint(widget.sizeHint())

        if row is None or row >= self.segment_list.count():
            self.segment_list.addItem(item)
            self.segment_list.setItemWidget(item, widget)
        else:
            self.segment_list.insertItem(row, item)
            self.segment_list.setItemWidget(item, widget)

    def pause_other_players(self, playing_id: str) -> None:
        for index in range(self.segment_list.count()):
            item = self.segment_list.item(index)
            widget = self.segment_list.itemWidget(item)
            if isinstance(widget, SegmentItemWidget) and widget.segment.segment_id != playing_id:
                widget.pause()

    def delete_segment(self, segment_id: str) -> None:
        for row in range(self.segment_list.count()):
            item = self.segment_list.item(row)
            widget = self.segment_list.itemWidget(item)
            if not isinstance(widget, SegmentItemWidget):
                continue
            if widget.segment.segment_id == segment_id:
                widget.pause()
                segment = widget.segment
                self.deleted_stack.append((segment, row))
                self.undo_button.setEnabled(True)
                self.segment_list.takeItem(row)

                self.segments = [seg for seg in self.segments if seg.segment_id != segment_id]
                self.refresh_segment_titles()
                self.rebuild_continuous_master()
                self.update_stats_label()
                self.persist_session_metadata()

                self.statusBar().showMessage("녹음 파트를 삭제했습니다.", 2500)
                return

    def undo_delete(self) -> None:
        if not self.deleted_stack:
            self.undo_button.setEnabled(False)
            return

        segment, row = self.deleted_stack.pop()
        row = min(row, self.segment_list.count())

        self.segments.insert(row, segment)
        self.add_segment_item(segment, row)
        self.refresh_segment_titles()
        self.rebuild_continuous_master()
        self.update_stats_label()
        self.persist_session_metadata()

        self.undo_button.setEnabled(bool(self.deleted_stack))
        self.statusBar().showMessage("삭제를 되돌렸습니다.", 2500)

    def sync_segments_from_ui(self) -> None:
        ordered: list[Segment] = []
        for row in range(self.segment_list.count()):
            item = self.segment_list.item(row)
            widget = self.segment_list.itemWidget(item)
            if isinstance(widget, SegmentItemWidget):
                ordered.append(widget.segment)

        self.segments = ordered
        self.refresh_segment_titles()
        self.rebuild_continuous_master()
        self.update_stats_label()
        self.persist_session_metadata()
        self.statusBar().showMessage("순서를 변경했습니다.", 2000)

    def duplicate_segment(self, segment_id: str) -> None:
        source_segment: Segment | None = None
        insert_row = len(self.segments)
        for idx, segment in enumerate(self.segments):
            if segment.segment_id == segment_id:
                source_segment = segment
                insert_row = idx + 1
                break

        if source_segment is None:
            return

        if self.segment_dir is None:
            self.create_new_session()
        if self.segment_dir is None:
            self.show_error("세션 폴더를 준비하지 못했습니다.")
            return

        new_segment_id = str(uuid.uuid4())
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        new_file_name = f"segment_{timestamp}_{new_segment_id[:6]}_copy.mp3"
        new_cache_name = f"segment_{timestamp}_{new_segment_id[:6]}_copy.npz"
        new_file_path = os.path.join(self.segment_dir, new_file_name)
        new_cache_path = os.path.join(self.segment_dir, new_cache_name)

        try:
            encode_pcm_to_mp3(source_segment.pcm, source_segment.sample_rate, new_file_path)
            self._save_pcm_cache(new_cache_path, source_segment.pcm, source_segment.sample_rate)
        except Exception as exc:
            self.show_error(f"복제 저장 실패: {exc}")
            return

        duplicated = Segment(
            segment_id=new_segment_id,
            title="",
            file_path=new_file_path,
            pcm=source_segment.pcm.copy(),
            sample_rate=source_segment.sample_rate,
            duration_ms=source_segment.duration_ms,
            transcript=source_segment.transcript,
            pcm_cache_path=new_cache_path,
        )

        self.segments.insert(insert_row, duplicated)
        self.add_segment_item(duplicated, insert_row)
        self.refresh_segment_titles()
        self.rebuild_continuous_master()
        self.update_stats_label()
        self.persist_session_metadata()
        self.statusBar().showMessage("녹음 파트를 복제했습니다.", 2000)

    def refresh_segment_titles(self) -> None:
        for index, segment in enumerate(self.segments, start=1):
            segment.title = f"문장 {index}"

        for row in range(self.segment_list.count()):
            item = self.segment_list.item(row)
            widget = self.segment_list.itemWidget(item)
            if isinstance(widget, SegmentItemWidget):
                widget.segment.title = f"문장 {row + 1}"
                widget.title_label.setText(widget.segment.title)
                widget.transcript_label.setText(widget.segment.transcript if widget.segment.transcript else "(대본 없음)")

    def rebuild_continuous_master(self) -> None:
        if self.output_dir is None:
            return

        master_pcm = merge_pcm_segments(segment.pcm for segment in self.segments)
        output_path = os.path.join(self.output_dir, "continuous_master.mp3")

        if master_pcm.size == 0:
            if os.path.exists(output_path):
                os.remove(output_path)
            if self.current_session_id is not None:
                self.path_label.setText(
                    f"자동 누적 파일: recording_sessions/{self.current_session_id}/output/(녹음 없음)"
                )
            else:
                self.path_label.setText("자동 누적 파일: (세션 시작 전)")
            return

        encode_pcm_to_mp3(master_pcm, self.recorder.sample_rate, output_path)
        if self.current_session_id is not None:
            self.path_label.setText(
                f"자동 누적 파일: recording_sessions/{self.current_session_id}/output/continuous_master.mp3"
            )

    def merge_all_segments(self) -> None:
        if not self.segments:
            self.show_error("병합할 녹음 파트가 없습니다.")
            return

        if self.output_dir is None:
            self.show_error("세션 폴더가 아직 준비되지 않았습니다.")
            return

        default_name = f"merged_{time.strftime('%Y%m%d_%H%M%S')}.mp3"
        target_path, _ = QFileDialog.getSaveFileName(
            self,
            "병합 파일 저장",
            os.path.join(self.output_dir, default_name),
            "MP3 Files (*.mp3)",
        )

        if not target_path:
            return

        merged_pcm = merge_pcm_segments(segment.pcm for segment in self.segments)
        if merged_pcm.size == 0:
            self.show_error("병합할 녹음 데이터가 비어 있습니다.")
            return

        try:
            encode_pcm_to_mp3(merged_pcm, self.recorder.sample_rate, target_path)
            QMessageBox.information(self, "병합 완료", f"병합 파일 저장 완료\n{target_path}")
        except Exception as exc:
            self.show_error(f"병합 실패: {exc}")

    def on_recorder_state_changed(self, is_recording: bool, is_paused: bool) -> None:
        self.pause_button.setEnabled(is_recording)
        self.stop_button.setEnabled(is_recording)

        if is_recording and is_paused:
            if self.record_started_monotonic is not None:
                self.record_elapsed_total_ms += int((time.monotonic() - self.record_started_monotonic) * 1000)
                self.record_started_monotonic = None
            self.elapsed_timer.stop()
            self.update_record_elapsed_label()
            self.status_label.setText("녹음 일시정지")
            self.pause_button.setText("재개")
            self.record_button.setEnabled(False)
        elif is_recording:
            if self.record_started_monotonic is None:
                self.record_started_monotonic = time.monotonic()
            if not self.elapsed_timer.isActive():
                self.elapsed_timer.start()
            self.update_record_elapsed_label()
            self.status_label.setText("녹음 중")
            self.pause_button.setText("일시정지")
            self.record_button.setEnabled(False)
        else:
            if self.record_started_monotonic is not None:
                self.record_elapsed_total_ms += int((time.monotonic() - self.record_started_monotonic) * 1000)
            self.record_started_monotonic = None
            self.elapsed_timer.stop()
            self.update_record_elapsed_label()
            self.status_label.setText("대기 중")
            self.pause_button.setText("일시정지")
            self.record_button.setEnabled(True)

    @staticmethod
    def _to_mmss(ms: int) -> str:
        total_seconds = max(ms // 1000, 0)
        return f"{total_seconds // 60:02d}:{total_seconds % 60:02d}"

    def update_record_elapsed_label(self) -> None:
        elapsed_ms = self.record_elapsed_total_ms
        if self.record_started_monotonic is not None:
            elapsed_ms += int((time.monotonic() - self.record_started_monotonic) * 1000)
        self.record_elapsed_label.setText(f"녹음 시간: {self._to_mmss(elapsed_ms)}")
        if self.recorder.is_recording and not self.recorder.is_paused:
            self.status_label.setText(f"녹음 중 ({self._to_mmss(elapsed_ms)})")

    def show_error(self, message: str) -> None:
        self.statusBar().showMessage(message, 4000)
        QMessageBox.warning(self, "오류", message)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
