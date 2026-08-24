import os
import sys
import shutil
import tempfile
import traceback
import math
from collections import OrderedDict
from typing import Dict, Optional, List, Tuple, Sequence, Set, Callable, Iterable
import numpy as np

# Set Qt image allocation limit before importing PyQt6
# This allows loading of large scientific images (>256MB)
os.environ['QT_IMAGEIO_MAXALLOC'] = '2073741824'  # 1GB in bytes
from PyQt6 import QtCore, QtGui, QtWidgets
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
# Disable PIL image size limit to allow loading large scientific images
Image.MAX_IMAGE_PIXELS = None
from skimage import io, measure
from skimage.feature import canny
from fracstack.core import analyze_image
from fracstack.boxcount import dynamic_boxcount
from fracstack.image_processing import invert_array, find_largest_smallest_objects
from fracstack.visualization import plot_object_outlines
from fracstack.tiling import assemble_tiles, generate_random_rearrangements, split_image_into_tiles

class WorkerSignals(QtCore.QObject):
    finished = QtCore.pyqtSignal()
    error = QtCore.pyqtSignal(str)
    result = QtCore.pyqtSignal(object)
    progress = QtCore.pyqtSignal(object)

class Worker(QtCore.QRunnable):

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self.signals = WorkerSignals()
        self._progress_callback = kwargs.pop("progress_callback", None)
        if kwargs.pop("progress_signal", False) and self._progress_callback is None:
            self._progress_callback = self.signals.progress.emit
        self._kwargs = kwargs
    @QtCore.pyqtSlot()

    def run(self) -> None:
        try:
            if self._progress_callback is not None:
                result = self._fn(*self._args, progress_callback=self._progress_callback, **self._kwargs)
            else:
                result = self._fn(*self._args, **self._kwargs)
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        else:
            self.signals.result.emit(result)
        finally:
            self.signals.finished.emit()

class FeetInchesInput(QtWidgets.QWidget):

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.feet_spin = QtWidgets.QSpinBox()
        self.feet_spin.setRange(0, 100000)
        self.feet_spin.setSuffix(" ft")

        self.inch_spin = QtWidgets.QDoubleSpinBox()
        self.inch_spin.setRange(0.0, 11.99)
        self.inch_spin.setDecimals(2)
        self.inch_spin.setSuffix(" in")

        layout.addWidget(self.feet_spin)
        layout.addWidget(self.inch_spin)
        self._apply_spinbox_style(self.feet_spin)
        self._apply_spinbox_style(self.inch_spin)

    def total_inches(self) -> float:
        return self.feet_spin.value() * 12 + self.inch_spin.value()

    def set_total_inches(self, inches: float) -> None:
        inches = max(0.0, float(inches))
        feet = int(inches // 12)
        remaining = inches - feet * 12
        self.feet_spin.setValue(feet)
        self.inch_spin.setValue(remaining)

    @staticmethod
    def _apply_spinbox_style(widget: QtWidgets.QAbstractSpinBox) -> None:
        widget.setMinimumHeight(32)
        widget.setMinimumWidth(110)
        widget.setStyleSheet(
            """
            QSpinBox, QDoubleSpinBox {
                min-height: 32px;
                padding-right: 32px;
                font-size: 13px;
            }
            QSpinBox::up-button, QSpinBox::down-button,
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
                width: 26px;
                height: 18px;
            }
            """
        )


class RearrangementDialog(QtWidgets.QDialog):

    def __init__(self, parent: Optional[QtWidgets.QWidget], image_shape: Tuple[int, int]) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate tiled images")
        self.setModal(True)
        self._result: Optional[Dict[str, object]] = None

        self.image_height, self.image_width = image_shape

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(12, 12, 12, 12)

        info_label = QtWidgets.QLabel(
            f"Current processed image size: {self.image_width} px (width) × {self.image_height} px (height)"
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        # Tile definition mode
        mode_group = QtWidgets.QGroupBox("Tile definition")
        mode_layout = QtWidgets.QVBoxLayout(mode_group)
        self.tile_mode_combo = QtWidgets.QComboBox()
        self.tile_mode_combo.addItem("Define by tile size", "size")
        self.tile_mode_combo.addItem("Define by number of tiles", "count")
        mode_layout.addWidget(self.tile_mode_combo)

        self.tile_mode_stack = QtWidgets.QStackedWidget()
        mode_layout.addWidget(self.tile_mode_stack)
        layout.addWidget(mode_group)

        # --- Tile size page ---
        size_widget = QtWidgets.QWidget()
        size_layout = QtWidgets.QVBoxLayout(size_widget)
        size_layout.setSpacing(8)

        unit_row = QtWidgets.QHBoxLayout()
        unit_label = QtWidgets.QLabel("Units:")
        self.unit_mode_combo = QtWidgets.QComboBox()
        self.unit_mode_combo.addItem("Pixels", "pixels")
        self.unit_mode_combo.addItem("Meters", "meters")
        self.unit_mode_combo.addItem("Feet & Inches", "feet_inches")
        unit_row.addWidget(unit_label)
        unit_row.addWidget(self.unit_mode_combo, 1)
        size_layout.addLayout(unit_row)

        self.unit_stack = QtWidgets.QStackedWidget()
        size_layout.addWidget(self.unit_stack)

        # Pixels form
        pixels_widget = QtWidgets.QWidget()
        pixels_layout = QtWidgets.QFormLayout(pixels_widget)
        pixels_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.pixel_tile_width = QtWidgets.QSpinBox()
        self.pixel_tile_width.setRange(1, max(self.image_width, 10000))
        self.pixel_tile_width.setValue(max(1, self.image_width // 4))
        self.pixel_tile_height = QtWidgets.QSpinBox()
        self.pixel_tile_height.setRange(1, max(self.image_height, 10000))
        self.pixel_tile_height.setValue(max(1, self.image_height // 4))
        pixels_layout.addRow("Tile width (px):", self.pixel_tile_width)
        pixels_layout.addRow("Tile height (px):", self.pixel_tile_height)
        self.unit_stack.addWidget(pixels_widget)

        # Meters form
        meters_widget = QtWidgets.QWidget()
        meters_layout = QtWidgets.QFormLayout(meters_widget)
        meters_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.image_width_m = QtWidgets.QDoubleSpinBox()
        self.image_width_m.setRange(0.001, 1_000_000.0)
        self.image_width_m.setDecimals(4)
        self.image_width_m.setValue(1.0)
        self.image_height_m = QtWidgets.QDoubleSpinBox()
        self.image_height_m.setRange(0.001, 1_000_000.0)
        self.image_height_m.setDecimals(4)
        self.image_height_m.setValue(1.0)
        self.tile_width_m = QtWidgets.QDoubleSpinBox()
        self.tile_width_m.setRange(0.001, 1_000_000.0)
        self.tile_width_m.setDecimals(4)
        self.tile_width_m.setValue(0.25)
        self.tile_height_m = QtWidgets.QDoubleSpinBox()
        self.tile_height_m.setRange(0.001, 1_000_000.0)
        self.tile_height_m.setDecimals(4)
        self.tile_height_m.setValue(0.25)
        meters_layout.addRow("Image width (m):", self.image_width_m)
        meters_layout.addRow("Image height (m):", self.image_height_m)
        meters_layout.addRow("Tile width (m):", self.tile_width_m)
        meters_layout.addRow("Tile height (m):", self.tile_height_m)
        self.unit_stack.addWidget(meters_widget)

        # Feet & inches form
        feet_widget = QtWidgets.QWidget()
        feet_layout = QtWidgets.QFormLayout(feet_widget)
        feet_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.image_width_ft = FeetInchesInput()
        self.image_height_ft = FeetInchesInput()
        self.tile_width_ft = FeetInchesInput()
        self.tile_height_ft = FeetInchesInput()
        self.image_width_ft.set_total_inches(24.0)
        self.image_height_ft.set_total_inches(24.0)
        self.tile_width_ft.set_total_inches(6.0)
        self.tile_height_ft.set_total_inches(6.0)
        feet_layout.addRow("Image width:", self.image_width_ft)
        feet_layout.addRow("Image height:", self.image_height_ft)
        feet_layout.addRow("Tile width:", self.tile_width_ft)
        feet_layout.addRow("Tile height:", self.tile_height_ft)
        self.unit_stack.addWidget(feet_widget)

        self.tile_mode_stack.addWidget(size_widget)

        # --- Tile count page ---
        count_widget = QtWidgets.QWidget()
        count_layout = QtWidgets.QFormLayout(count_widget)
        count_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.count_width_spin = QtWidgets.QSpinBox()
        self.count_width_spin.setRange(1, 512)
        self.count_width_spin.setValue(4)
        self.count_height_spin = QtWidgets.QSpinBox()
        self.count_height_spin.setRange(1, 512)
        self.count_height_spin.setValue(4)
        count_layout.addRow("Tiles across width:", self.count_width_spin)
        count_layout.addRow("Tiles across height:", self.count_height_spin)
        self.tile_mode_stack.addWidget(count_widget)

        # Rearrangement parameters
        settings_group = QtWidgets.QGroupBox("Rearrangement parameters")
        settings_layout = QtWidgets.QFormLayout(settings_group)
        settings_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.rearrangements_spin = QtWidgets.QSpinBox()
        self.rearrangements_spin.setRange(1, 1000)
        self.rearrangements_spin.setValue(3)
        self.seed_input = QtWidgets.QLineEdit()
        self.seed_input.setPlaceholderText("Optional (integer)")
        settings_layout.addRow("Number of rearrangements:", self.rearrangements_spin)
        settings_layout.addRow("Random seed:", self.seed_input)
        layout.addWidget(settings_group)

        # Buttons
        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.tile_mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.unit_mode_combo.currentIndexChanged.connect(self._on_unit_changed)
        self._on_mode_changed(self.tile_mode_combo.currentIndex())
        self._on_unit_changed(self.unit_mode_combo.currentIndex())
        self._apply_spinbox_styling()

    def _on_mode_changed(self, index: int) -> None:
        self.tile_mode_stack.setCurrentIndex(index)

    def _on_unit_changed(self, index: int) -> None:
        self.unit_stack.setCurrentIndex(index)

    def accept(self) -> None:
        try:
            self._result = self._collect_configuration()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid settings", str(exc))
            return
        super().accept()

    def get_result(self) -> Optional[Dict[str, object]]:
        return self._result

    def _collect_configuration(self) -> Dict[str, object]:
        tile_mode = self.tile_mode_combo.currentData()
        unit_mode = self.unit_mode_combo.currentData()
        width_px = self.image_width
        height_px = self.image_height

        if tile_mode == "size":
            tile_width_px, tile_height_px = self._compute_size_mode_pixels(unit_mode, width_px, height_px)
            cols = math.ceil(width_px / tile_width_px)
            rows = math.ceil(height_px / tile_height_px)
        elif tile_mode == "count":
            cols = self.count_width_spin.value()
            rows = self.count_height_spin.value()
            if cols <= 0 or rows <= 0:
                raise ValueError("Number of tiles across width and height must be positive.")
            tile_width_px = max(1, math.ceil(width_px / cols))
            tile_height_px = max(1, math.ceil(height_px / rows))
            unit_mode = "pixels"
        else:
            raise ValueError("Unsupported tile mode selected.")

        if tile_width_px <= 0 or tile_height_px <= 0:
            raise ValueError("Tile dimensions must be positive after conversion.")

        n_rearrangements = self.rearrangements_spin.value()
        seed_text = self.seed_input.text().strip()
        seed: Optional[int]
        if seed_text:
            try:
                seed = int(seed_text, 10)
            except ValueError as exc:
                raise ValueError("Random seed must be an integer.") from exc
        else:
            seed = None

        return {
            "tile_mode": tile_mode,
            "unit_mode": unit_mode,
            "cols": cols,
            "rows": rows,
            "tile_width_px": int(tile_width_px),
            "tile_height_px": int(tile_height_px),
            "n": n_rearrangements,
            "seed": seed,
        }

    def _compute_size_mode_pixels(self, unit_mode: str, width_px: int, height_px: int) -> Tuple[int, int]:
        if unit_mode == "pixels":
            return self.pixel_tile_width.value(), self.pixel_tile_height.value()

        if unit_mode == "meters":
            img_width_m = self.image_width_m.value()
            img_height_m = self.image_height_m.value()
            tile_width_m = self.tile_width_m.value()
            tile_height_m = self.tile_height_m.value()
            if img_width_m <= 0 or img_height_m <= 0:
                raise ValueError("Image dimensions must be greater than zero.")
            if tile_width_m <= 0 or tile_height_m <= 0:
                raise ValueError("Tile dimensions must be greater than zero.")
            px_per_meter_width = width_px / img_width_m
            px_per_meter_height = height_px / img_height_m
            tile_width_px = max(1, int(round(tile_width_m * px_per_meter_width)))
            tile_height_px = max(1, int(round(tile_height_m * px_per_meter_height)))
            return tile_width_px, tile_height_px

        if unit_mode == "feet_inches":
            img_width_in = self.image_width_ft.total_inches()
            img_height_in = self.image_height_ft.total_inches()
            tile_width_in = self.tile_width_ft.total_inches()
            tile_height_in = self.tile_height_ft.total_inches()
            if img_width_in <= 0 or img_height_in <= 0:
                raise ValueError("Image dimensions must be greater than zero.")
            if tile_width_in <= 0 or tile_height_in <= 0:
                raise ValueError("Tile dimensions must be greater than zero.")
            px_per_in_width = width_px / img_width_in
            px_per_in_height = height_px / img_height_in
            tile_width_px = max(1, int(round(tile_width_in * px_per_in_width)))
            tile_height_px = max(1, int(round(tile_height_in * px_per_in_height)))
            return tile_width_px, tile_height_px

        raise ValueError("Unsupported unit selection.")

    def _apply_spinbox_styling(self) -> None:
        spin_widgets: List[QtWidgets.QAbstractSpinBox] = [
            self.pixel_tile_width,
            self.pixel_tile_height,
            self.image_width_m,
            self.image_height_m,
            self.tile_width_m,
            self.tile_height_m,
            self.count_width_spin,
            self.count_height_spin,
            self.rearrangements_spin,
        ]
        for widget in spin_widgets:
            widget.setMinimumHeight(32)
            widget.setMinimumWidth(120)
            widget.setStyleSheet(
                """
                QSpinBox, QDoubleSpinBox {
                    min-height: 32px;
                    padding-right: 32px;
                    font-size: 13px;
                }
                QSpinBox::up-button, QDoubleSpinBox::up-button,
                QSpinBox::down-button, QDoubleSpinBox::down-button {
                    width: 26px;
                    height: 20px;
                }
                """
            )

class JitterDialog(QtWidgets.QDialog):

    def __init__(self, parent: Optional[QtWidgets.QWidget]) -> None:
        super().__init__(parent)
        self.setWindowTitle("Object jitter settings")
        self.setModal(True)
        self._result: Optional[Dict[str, object]] = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        description = QtWidgets.QLabel(
            "Randomly translate detected objects by a fixed distance or a selected range.\n"
            "Use this to create perturbed variants for downstream analysis."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        mode_group_box = QtWidgets.QGroupBox("Distance mode")
        mode_layout = QtWidgets.QVBoxLayout(mode_group_box)
        mode_layout.setSpacing(6)
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.constant_radio = QtWidgets.QRadioButton("Use a fixed distance")
        self.range_radio = QtWidgets.QRadioButton("Use a random distance between bounds")
        self.constant_radio.setChecked(True)
        self.mode_group.addButton(self.constant_radio)
        self.mode_group.addButton(self.range_radio)
        mode_layout.addWidget(self.constant_radio)
        mode_layout.addWidget(self.range_radio)
        layout.addWidget(mode_group_box)

        self.mode_stack = QtWidgets.QStackedWidget()
        layout.addWidget(self.mode_stack)

        constant_widget = QtWidgets.QWidget()
        constant_form = QtWidgets.QFormLayout(constant_widget)
        constant_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.distance_spin, distance_widget = self._create_arrow_spinbox(1, 10000, 10, unit="px", placeholder="Pixels")
        constant_form.addRow("Jitter distance:", distance_widget)
        self.mode_stack.addWidget(constant_widget)

        range_widget = QtWidgets.QWidget()
        range_form = QtWidgets.QFormLayout(range_widget)
        range_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.min_distance_spin, min_widget = self._create_arrow_spinbox(1, 10000, 1, unit="px", placeholder="Min pixels")
        self.max_distance_spin, max_widget = self._create_arrow_spinbox(1, 10000, 100, unit="px", placeholder="Max pixels")
        range_form.addRow("Minimum distance:", min_widget)
        range_form.addRow("Maximum distance:", max_widget)
        self.range_sampling_mode = QtWidgets.QComboBox()
        self.range_sampling_mode.addItem("One distance per jittered image", "per_result")
        self.range_sampling_mode.addItem("Random distance per object", "per_object")
        self.range_sampling_mode.addItem("Distance proportional to object size", "size_scaled")
        range_form.addRow("Range sampling:", self.range_sampling_mode)
        self.mode_stack.addWidget(range_widget)

        self.constant_radio.toggled.connect(self._update_mode_stack)
        self._update_mode_stack(self.constant_radio.isChecked())

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        layout.addLayout(form)

        self.iterations_spin, iterations_widget = self._create_arrow_spinbox(1, 250, 3, unit="copies", placeholder="Count")
        form.addRow("Copies to generate:", iterations_widget)

        self.direction_mode = QtWidgets.QComboBox()
        self.direction_mode.addItem("Random per object", "per_object")
        self.direction_mode.addItem("Random per jitter result", "per_result")
        form.addRow("Direction mode:", self.direction_mode)

        self.prevent_overlap_check = QtWidgets.QCheckBox("Prevent object overlap")
        self.prevent_overlap_check.setChecked(False)
        form.addRow("Placement:", self.prevent_overlap_check)

        self.seed_input = QtWidgets.QLineEdit()
        self.seed_input.setPlaceholderText("Optional integer")
        form.addRow("Random seed:", self.seed_input)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def accept(self) -> None:
        seed_text = self.seed_input.text().strip()
        seed_value: Optional[int] = None
        if seed_text:
            try:
                seed_value = int(seed_text, 10)
            except ValueError:
                QtWidgets.QMessageBox.warning(self, "Invalid seed", "Seed must be an integer.")
                return
        mode = "constant" if self.constant_radio.isChecked() else "range"
        distance = self.distance_spin.value()
        min_distance = self.min_distance_spin.value()
        max_distance = self.max_distance_spin.value()
        if mode == "range":
            if min_distance <= 0 or max_distance <= 0:
                QtWidgets.QMessageBox.warning(self, "Invalid bounds", "Distances must be positive.")
                return
            if min_distance > max_distance:
                QtWidgets.QMessageBox.warning(self, "Invalid bounds", "Minimum distance must be ≤ maximum distance.")
                return
        self._result = {
            "distance_mode": mode,
            "distance": distance,
            "min_distance": min_distance,
            "max_distance": max_distance,
            "distance_scope": self.range_sampling_mode.currentData(),
            "count": self.iterations_spin.value(),
            "direction_mode": self.direction_mode.currentData(),
            "prevent_overlap": self.prevent_overlap_check.isChecked(),
            "seed": seed_value,
        }
        super().accept()

    def get_result(self) -> Optional[Dict[str, object]]:
        return self._result

    def _update_mode_stack(self, is_constant: bool) -> None:
        self.mode_stack.setCurrentIndex(0 if is_constant else 1)

    def _create_arrow_spinbox(
        self,
        minimum: int,
        maximum: int,
        value: int,
        *,
        unit: Optional[str] = None,
        placeholder: str = "",
    ) -> tuple[QtWidgets.QSpinBox, QtWidgets.QWidget]:
        spin = QtWidgets.QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setAccelerated(True)
        spin.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        spin.setStyleSheet(
            """
            QSpinBox {
                background-color: #0f0f0f;
                color: #f0f0f0;
                border: 1px solid #4a4a4a;
                border-radius: 3px;
                padding: 4px;
            }
            QSpinBox:focus {
                border: 1px solid #909090;
            }
            """
        )
        line_edit = spin.lineEdit()
        if line_edit:
            line_edit.setPlaceholderText(placeholder)
            line_edit.setClearButtonEnabled(True)

        container = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        def _make_button(arrow: QtCore.Qt.ArrowType, callback: Callable[[], None]) -> QtWidgets.QToolButton:
            btn = QtWidgets.QToolButton()
            btn.setArrowType(arrow)
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            btn.setAutoRepeat(True)
            btn.setAutoRepeatInterval(80)
            btn.clicked.connect(callback)
            btn.setStyleSheet(
                """
                QToolButton {
                    background-color: #1a1a1a;
                    border: 1px solid #4a4a4a;
                    border-radius: 3px;
                    padding: 4px;
                }
                QToolButton:hover {
                    border: 1px solid #6a6a6a;
                }
                """
            )
            return btn

        layout.addWidget(_make_button(QtCore.Qt.ArrowType.LeftArrow, spin.stepDown))
        layout.addWidget(spin, 1)
        if unit:
            unit_label = QtWidgets.QLabel(unit)
            unit_label.setStyleSheet("QLabel { color: #b0b0b0; }")
            layout.addWidget(unit_label)
        layout.addWidget(_make_button(QtCore.Qt.ArrowType.RightArrow, spin.stepUp))
        return spin, container

class JitterHighlightDialog(QtWidgets.QDialog):

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget],
        defaults: Optional[Dict[str, object]] = None,
        *,
        title: str = "Highlight options",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self._result: Optional[Dict[str, object]] = None
        defaults = defaults or {}

        layout = QtWidgets.QFormLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 12, 12, 12)

        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("No highlight", "none")
        self.mode_combo.addItem("Top N images", "top_n")
        self.mode_combo.addItem("Top % of images", "top_percent")
        layout.addRow("Highlight mode:", self.mode_combo)

        self.mode_stack = QtWidgets.QStackedWidget()
        layout.addRow("", self.mode_stack)

        self.top_n_spin = QtWidgets.QSpinBox()
        self.top_n_spin.setRange(1, 500)
        self.top_n_spin.setValue(int(defaults.get("value", 5) or 5))
        top_n_widget = QtWidgets.QWidget()
        n_layout = QtWidgets.QHBoxLayout(top_n_widget)
        n_layout.setContentsMargins(0, 0, 0, 0)
        n_layout.addWidget(self._wrap_spinbox_with_arrows(self.top_n_spin, placeholder="Count"))
        n_layout.addStretch(1)
        self.mode_stack.addWidget(top_n_widget)

        top_percent_widget = QtWidgets.QWidget()
        p_layout = QtWidgets.QHBoxLayout(top_percent_widget)
        p_layout.setContentsMargins(0, 0, 0, 0)
        self.top_percent_spin = QtWidgets.QDoubleSpinBox()
        self.top_percent_spin.setRange(0.1, 100.0)
        self.top_percent_spin.setDecimals(1)
        self.top_percent_spin.setSingleStep(0.5)
        self.top_percent_spin.setValue(float(defaults.get("value", 20.0) or 20.0))
        p_layout.addWidget(self._wrap_spinbox_with_arrows(self.top_percent_spin, unit="%", placeholder="Percent"))
        p_layout.addStretch(1)
        self.mode_stack.addWidget(top_percent_widget)

        self.metric_combo = QtWidgets.QComboBox()
        self.metric_combo.addItem("R² (highest first)", "r2")
        self.metric_combo.addItem("D value (highest first)", "d")
        layout.addRow("Ranking metric:", self.metric_combo)

        self.enable_d_range = QtWidgets.QCheckBox("Limit to D-value range")
        layout.addRow(self.enable_d_range)

        d_range_widget = QtWidgets.QWidget()
        d_layout = QtWidgets.QHBoxLayout(d_range_widget)
        d_layout.setContentsMargins(0, 0, 0, 0)
        self.d_min_spin = QtWidgets.QDoubleSpinBox()
        self.d_min_spin.setRange(0.0, 4.0)
        self.d_min_spin.setDecimals(3)
        self.d_min_spin.setValue(float(defaults.get("d_min", 0.0) or 0.0))
        self.d_max_spin = QtWidgets.QDoubleSpinBox()
        self.d_max_spin.setRange(0.0, 4.0)
        self.d_max_spin.setDecimals(3)
        self.d_max_spin.setValue(float(defaults.get("d_max", 3.0) or 3.0))
        d_layout.addWidget(QtWidgets.QLabel("Min"))
        d_layout.addWidget(self._wrap_spinbox_with_arrows(self.d_min_spin, placeholder="Min D"))
        d_layout.addSpacing(8)
        d_layout.addWidget(QtWidgets.QLabel("Max"))
        d_layout.addWidget(self._wrap_spinbox_with_arrows(self.d_max_spin, placeholder="Max D"))
        layout.addRow(d_range_widget)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addRow(button_box)

        # Apply defaults
        mode_value = defaults.get("mode", "none")
        mode_index = self.mode_combo.findData(mode_value)
        self.mode_combo.setCurrentIndex(mode_index if mode_index >= 0 else 0)
        metric_value = defaults.get("metric", "r2")
        metric_index = self.metric_combo.findData(metric_value)
        self.metric_combo.setCurrentIndex(metric_index if metric_index >= 0 else 0)
        d_enabled = bool(defaults.get("d_range_enabled"))
        self.enable_d_range.setChecked(d_enabled)
        self._update_mode_stack()
        self.mode_combo.currentIndexChanged.connect(self._update_mode_stack)

    def _update_mode_stack(self) -> None:
        mode = self.mode_combo.currentData()
        if mode == "top_percent":
            self.mode_stack.setCurrentIndex(1)
        else:
            self.mode_stack.setCurrentIndex(0)

    def accept(self) -> None:
        mode = self.mode_combo.currentData()
        if mode == "top_percent":
            value = float(self.top_percent_spin.value())
        elif mode == "top_n":
            value = int(self.top_n_spin.value())
        else:
            value = None
        d_min = float(self.d_min_spin.value())
        d_max = float(self.d_max_spin.value())
        if self.enable_d_range.isChecked() and d_min > d_max:
            QtWidgets.QMessageBox.warning(self, "Invalid D range", "Minimum D value must be ≤ maximum D value.")
            return
        self._result = {
            "mode": mode,
            "value": value,
            "metric": self.metric_combo.currentData(),
            "d_range_enabled": self.enable_d_range.isChecked(),
            "d_min": d_min,
            "d_max": d_max,
        }
        super().accept()

    def get_config(self) -> Dict[str, object]:
        return self._result or {
            "mode": "none",
            "value": None,
            "metric": "r2",
            "d_range_enabled": False,
            "d_min": 0.0,
            "d_max": 3.0,
        }

    def _wrap_spinbox_with_arrows(
        self,
        spin: QtWidgets.QAbstractSpinBox,
        *,
        unit: Optional[str] = None,
        placeholder: str = "",
    ) -> QtWidgets.QWidget:
        spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setAccelerated(True)
        spin.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        spin.setStyleSheet(
            """
            QSpinBox, QDoubleSpinBox {
                background-color: #0f0f0f;
                color: #f0f0f0;
                border: 1px solid #4a4a4a;
                border-radius: 3px;
                padding: 4px;
            }
            QSpinBox:focus, QDoubleSpinBox:focus {
                border: 1px solid #909090;
            }
            """
        )
        line_edit = spin.lineEdit()
        if line_edit and placeholder:
            line_edit.setPlaceholderText(placeholder)
            line_edit.setClearButtonEnabled(True)

        container = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        def _create_button(arrow: QtCore.Qt.ArrowType, callback: Callable[[], None]) -> QtWidgets.QToolButton:
            btn = QtWidgets.QToolButton()
            btn.setArrowType(arrow)
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            btn.setAutoRepeat(True)
            btn.setAutoRepeatInterval(80)
            btn.clicked.connect(callback)
            btn.setStyleSheet(
                """
                QToolButton {
                    background-color: #1a1a1a;
                    border: 1px solid #4a4a4a;
                    border-radius: 3px;
                    padding: 4px;
                }
                QToolButton:hover {
                    border: 1px solid #6a6a6a;
                }
                """
            )
            return btn

        layout.addWidget(_create_button(QtCore.Qt.ArrowType.LeftArrow, spin.stepDown))
        layout.addWidget(spin)
        if unit:
            label = QtWidgets.QLabel(unit)
            label.setStyleSheet("QLabel { color: #b0b0b0; }")
            layout.addWidget(label)
        layout.addWidget(_create_button(QtCore.Qt.ArrowType.RightArrow, spin.stepUp))
        return container


class SaveOptionsDialog(QtWidgets.QDialog):

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget],
        default_selection: Dict[str, bool],
        *,
        jitter_available: bool,
        highlight_available: bool,
        tile_available: bool,
        tile_highlight_available: bool,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save options")
        self.setModal(True)
        self._result: Optional[Dict[str, object]] = None
        self._figure_labels = list(default_selection.keys())
        self._jitter_available = jitter_available
        self._tile_available = tile_available

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        info_label = QtWidgets.QLabel(
            "Choose which analysis figures to save. "
            "Use highlighted options to save only jittered or tiled images marked by the active highlight filters."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("QLabel { color: #bbbbbb; font-size: 11px; }")
        layout.addWidget(info_label)

        figures_group = QtWidgets.QGroupBox("Figures to save")
        figures_layout = QtWidgets.QVBoxLayout(figures_group)
        figures_layout.setSpacing(4)
        self._figure_checkboxes: Dict[str, QtWidgets.QCheckBox] = {}
        for label in self._figure_labels:
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(bool(default_selection.get(label, False)))
            figures_layout.addWidget(cb)
            self._figure_checkboxes[label] = cb
        layout.addWidget(figures_group)

        jitter_group = QtWidgets.QGroupBox("Jittered image export")
        jitter_layout = QtWidgets.QVBoxLayout(jitter_group)
        jitter_layout.setSpacing(4)
        self.jitter_all_radio = QtWidgets.QRadioButton("Save all jittered images")
        self.jitter_highlight_radio = QtWidgets.QRadioButton("Save only highlighted jittered images")
        self.jitter_top_n_radio = QtWidgets.QRadioButton("Save top N highlighted jittered images")
        self.jitter_top_n_spin = QtWidgets.QSpinBox()
        self.jitter_top_n_spin.setRange(1, 100000)
        self.jitter_top_n_spin.setValue(10)
        self.jitter_top_n_spin.setEnabled(False)
        jitter_top_n_row = QtWidgets.QHBoxLayout()
        jitter_top_n_row.setContentsMargins(18, 0, 0, 0)
        jitter_top_n_row.addWidget(QtWidgets.QLabel("Top N:"))
        jitter_top_n_row.addWidget(self.jitter_top_n_spin)
        jitter_top_n_row.addStretch(1)
        jitter_layout.addWidget(self.jitter_all_radio)
        jitter_layout.addWidget(self.jitter_highlight_radio)
        jitter_layout.addWidget(self.jitter_top_n_radio)
        jitter_layout.addLayout(jitter_top_n_row)
        info_label = QtWidgets.QLabel()
        info_label.setWordWrap(True)
        info_label.setStyleSheet("QLabel { color: #bbbbbb; font-size: 11px; }")
        if not jitter_available:
            self.jitter_all_radio.setEnabled(False)
            self.jitter_highlight_radio.setEnabled(False)
            self.jitter_top_n_radio.setEnabled(False)
            self.jitter_top_n_spin.setEnabled(False)
            info_label.setText("No jittered images are available to save.")
        else:
            self.jitter_all_radio.setChecked(True)
            if highlight_available:
                info_label.setText("Highlighted jitter thumbnails will be saved first when selected.")
            else:
                self.jitter_highlight_radio.setEnabled(False)
                self.jitter_top_n_radio.setEnabled(False)
                self.jitter_top_n_spin.setEnabled(False)
                info_label.setText("No highlighted jittered images are available.")
        self.jitter_top_n_radio.toggled.connect(self.jitter_top_n_spin.setEnabled)
        jitter_layout.addWidget(info_label)
        layout.addWidget(jitter_group)

        tile_group = QtWidgets.QGroupBox("Tiled image export")
        tile_layout = QtWidgets.QVBoxLayout(tile_group)
        tile_layout.setSpacing(4)
        self.tile_all_radio = QtWidgets.QRadioButton("Save all tiled images")
        self.tile_highlight_radio = QtWidgets.QRadioButton("Save only highlighted tiled images")
        self.tile_top_n_radio = QtWidgets.QRadioButton("Save top N highlighted tiled images")
        self.tile_top_n_spin = QtWidgets.QSpinBox()
        self.tile_top_n_spin.setRange(1, 100000)
        self.tile_top_n_spin.setValue(10)
        self.tile_top_n_spin.setEnabled(False)
        tile_top_n_row = QtWidgets.QHBoxLayout()
        tile_top_n_row.setContentsMargins(18, 0, 0, 0)
        tile_top_n_row.addWidget(QtWidgets.QLabel("Top N:"))
        tile_top_n_row.addWidget(self.tile_top_n_spin)
        tile_top_n_row.addStretch(1)
        tile_layout.addWidget(self.tile_all_radio)
        tile_layout.addWidget(self.tile_highlight_radio)
        tile_layout.addWidget(self.tile_top_n_radio)
        tile_layout.addLayout(tile_top_n_row)
        tile_info_label = QtWidgets.QLabel()
        tile_info_label.setWordWrap(True)
        tile_info_label.setStyleSheet("QLabel { color: #bbbbbb; font-size: 11px; }")
        if not tile_available:
            self.tile_all_radio.setEnabled(False)
            self.tile_highlight_radio.setEnabled(False)
            self.tile_top_n_radio.setEnabled(False)
            self.tile_top_n_spin.setEnabled(False)
            tile_info_label.setText("No tiled images are available to save.")
        else:
            self.tile_all_radio.setChecked(True)
            if tile_highlight_available:
                tile_info_label.setText("Highlighted tiles will be saved first when selected.")
            else:
                self.tile_highlight_radio.setEnabled(False)
                self.tile_top_n_radio.setEnabled(False)
                self.tile_top_n_spin.setEnabled(False)
                tile_info_label.setText("No highlighted tiled images are available.")
        self.tile_top_n_radio.toggled.connect(self.tile_top_n_spin.setEnabled)
        tile_layout.addWidget(tile_info_label)
        layout.addWidget(tile_group)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.resize(360, self.sizeHint().height())

    def get_options(self) -> Dict[str, object]:
        return self._result or {
            "figures": [],
            "jitter_mode": "none",
            "tile_mode": "none",
            "jitter_top_n": 0,
            "tile_top_n": 0,
        }

    def accept(self) -> None:
        selected = [label for label, cb in self._figure_checkboxes.items() if cb.isChecked()]
        if not selected:
            QtWidgets.QMessageBox.warning(self, "No figures selected", "Select at least one figure to save.")
            return
        if not self._jitter_available:
            jitter_mode = "none"
        else:
            if self.jitter_top_n_radio.isChecked() and self.jitter_top_n_radio.isEnabled():
                jitter_mode = "top_n"
            elif self.jitter_highlight_radio.isChecked() and self.jitter_highlight_radio.isEnabled():
                jitter_mode = "highlighted"
            else:
                jitter_mode = "all"
        if not self._tile_available:
            tile_mode = "none"
        else:
            if self.tile_top_n_radio.isChecked() and self.tile_top_n_radio.isEnabled():
                tile_mode = "top_n"
            elif self.tile_highlight_radio.isChecked() and self.tile_highlight_radio.isEnabled():
                tile_mode = "highlighted"
            else:
                tile_mode = "all"
        self._result = {
            "figures": selected,
            "jitter_mode": jitter_mode,
            "tile_mode": tile_mode,
            "jitter_top_n": int(self.jitter_top_n_spin.value()),
            "tile_top_n": int(self.tile_top_n_spin.value()),
        }
        super().accept()

class AnalysisTargetDialog(QtWidgets.QDialog):

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget],
        *,
        original_available: bool,
        jitter_available: bool,
        tile_available: bool,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select analysis targets")
        self.setModal(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        info = QtWidgets.QLabel("Choose which image sets to analyze.")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.original_check = QtWidgets.QCheckBox("Original Images")
        self.original_check.setChecked(original_available)
        self.original_check.setEnabled(original_available)
        layout.addWidget(self.original_check)
        if not original_available:
            self.original_check.setToolTip("No original images are currently loaded.")

        self.jitter_check = QtWidgets.QCheckBox("Jittered Images")
        self.jitter_check.setChecked(jitter_available)
        self.jitter_check.setEnabled(jitter_available)
        layout.addWidget(self.jitter_check)
        if not jitter_available:
            self.jitter_check.setToolTip("Generate jittered images first to enable this option.")

        self.tile_check = QtWidgets.QCheckBox("Tiled Images")
        self.tile_check.setChecked(tile_available)
        self.tile_check.setEnabled(tile_available)
        layout.addWidget(self.tile_check)
        if not tile_available:
            self.tile_check.setToolTip("No tiled images are available yet.")

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        if original_available:
            self.original_check.setFocus()

    def get_targets(self) -> List[str]:
        result: List[str] = []
        if self.original_check.isChecked() and self.original_check.isEnabled():
            result.append("original")
        if self.jitter_check.isChecked() and self.jitter_check.isEnabled():
            result.append("jitter")
        if self.tile_check.isChecked() and self.tile_check.isEnabled():
            result.append("tile")
        return result

    def accept(self) -> None:
        targets = self.get_targets()
        if not targets:
            QtWidgets.QMessageBox.warning(self, "No targets selected", "Select at least one image set to analyze.")
            return
        super().accept()

class PanZoomGraphicsView(QtWidgets.QGraphicsView):

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item: Optional[QtWidgets.QGraphicsPixmapItem] = None
        self._current_pixmap = QtGui.QPixmap()
        self._current_image_path: Optional[str] = None
        self._zoom = 0
        self._panning = False
        self._pan_start = QtCore.QPoint()
        self.setRenderHints(
            QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor("#1e1e1e")))
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.viewport().setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setInteractive(True)
        self.viewport().setAttribute(QtCore.Qt.WidgetAttribute.WA_AcceptTouchEvents, False)
        # Ensure the viewport can receive wheel events
        self.viewport().installEventFilter(self)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.DefaultContextMenu)

    def set_image_path(self, path: str) -> None:
        if not path or not os.path.exists(path):
            return
        pixmap = QtGui.QPixmap(path)
        if pixmap.isNull():
            return
        self._set_pixmap(pixmap, path)

    def set_pixmap(self, pixmap: QtGui.QPixmap, path: Optional[str] = None) -> None:
        self._set_pixmap(pixmap, path)

    def _set_pixmap(self, pixmap: QtGui.QPixmap, path: Optional[str] = None) -> None:
        if pixmap.isNull():
            return
        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QtCore.QRectF(pixmap.rect()))
        self._current_pixmap = pixmap
        self._current_image_path = path
        self.reset_view()
        # Give focus to the view so it can receive wheel events immediately
        QtCore.QTimer.singleShot(100, self.setFocus)

    def reset_view(self) -> None:
        if not self._pixmap_item:
            return
        self._zoom = 0
        self.setTransform(QtGui.QTransform())
        self.fitInView(self._pixmap_item, QtCore.Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if not self._pixmap_item:
            event.ignore()
            return
        
        # Get scroll delta
        angle_delta = event.angleDelta()
        pixel_delta = event.pixelDelta()
        
        # Determine scroll amount
        # On macOS with trackpad, use angleDelta for zoom (more reliable)
        # pixelDelta is for smooth scrolling which we don't want for zoom
        scroll_amount = 0
        if not angle_delta.isNull():
            scroll_amount = angle_delta.y()
        elif not pixel_delta.isNull():
            # Fallback to pixel delta if angle delta not available
            scroll_amount = pixel_delta.y()
        
        if scroll_amount == 0:
            event.ignore()
            return
        
        # Ensure the view has focus
        if not self.hasFocus():
            self.setFocus()
        
        # Determine zoom direction and factor
        # Use smaller increments for smoother zooming
        if scroll_amount > 0:
            # Zoom in
            factor = 1.15
            self._zoom += 1
        else:
            # Zoom out
            factor = 1.0 / 1.15
            self._zoom -= 1
        
        # Reset view if zooming out too far
        if self._zoom < 0:
            self.reset_view()
            event.accept()
            return
        
        # Apply zoom transformation around mouse cursor
        self.scale(factor, factor)
        event.accept()

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        menu = QtWidgets.QMenu(self)
        has_pixmap = not self._current_pixmap.isNull()
        copy_image_action = menu.addAction("Copy Image")
        copy_image_action.setEnabled(has_pixmap)
        copy_path_action = menu.addAction("Copy Image Path")
        copy_path_action.setEnabled(bool(self._current_image_path))
        clipboard = QtWidgets.QApplication.clipboard()
        mime = clipboard.mimeData() if clipboard is not None else None
        has_clip_image = bool(mime) and (mime.hasImage() or mime.hasUrls())
        paste_action = menu.addAction("Paste Image")
        paste_action.setEnabled(has_clip_image)
        action = menu.exec(event.globalPos())
        if clipboard is None:
            super().contextMenuEvent(event)
            return
        if action == copy_image_action and has_pixmap:
            clipboard.setPixmap(self._current_pixmap)
            event.accept()
            return
        if action == copy_path_action and self._current_image_path:
            clipboard.setText(self._current_image_path)
            event.accept()
            return
        if action == paste_action and has_clip_image and mime is not None:
            pixmap = QtGui.QPixmap()
            path = None
            if mime.hasImage():
                image = clipboard.image()
                if not image.isNull():
                    pixmap = QtGui.QPixmap.fromImage(image)
            if pixmap.isNull() and mime.hasUrls():
                for url in mime.urls():
                    if url.isLocalFile():
                        candidate = url.toLocalFile()
                        candidate_pixmap = QtGui.QPixmap(candidate)
                        if not candidate_pixmap.isNull():
                            pixmap = candidate_pixmap
                            path = candidate
                            break
            if not pixmap.isNull():
                self.set_pixmap(pixmap, path)
                event.accept()
                return
        super().contextMenuEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        # Ensure the view has focus to receive wheel events (important for macOS)
        if not self.hasFocus():
            self.setFocus()
        
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._panning = True
            self._pan_start = event.pos()
            self.viewport().setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self._panning:
            self._panning = False
            self.viewport().setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        self.reset_view()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        # Handle Ctrl/Cmd + and - for zoom
        modifiers = event.modifiers()
        key = event.key()
        
        # Check for Ctrl (Windows/Linux) or Cmd (macOS)
        is_ctrl_cmd = (modifiers & QtCore.Qt.KeyboardModifier.ControlModifier) or (modifiers & QtCore.Qt.KeyboardModifier.MetaModifier)
        
        if is_ctrl_cmd and key in (QtCore.Qt.Key.Key_Plus, QtCore.Qt.Key.Key_Equal):
            # Zoom in
            if self._pixmap_item:
                self._zoom += 1
                self.scale(1.25, 1.25)
                event.accept()
                return
        elif is_ctrl_cmd and key in (QtCore.Qt.Key.Key_Minus, QtCore.Qt.Key.Key_Underscore):
            # Zoom out
            if self._pixmap_item:
                self._zoom -= 1
                if self._zoom < 0:
                    self.reset_view()
                else:
                    self.scale(0.8, 0.8)
                event.accept()
                return
        elif is_ctrl_cmd and key == QtCore.Qt.Key.Key_0:
            # Reset zoom
            if self._pixmap_item:
                self.reset_view()
                event.accept()
                return
        
        # Ignore arrow keys (used for image navigation)
        if key in (
            QtCore.Qt.Key.Key_Left,
            QtCore.Qt.Key.Key_Right,
            QtCore.Qt.Key.Key_Up,
            QtCore.Qt.Key.Key_Down,
        ):
            event.ignore()
            return
        super().keyPressEvent(event)

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Filter events to ensure wheel events are captured."""
        if obj == self.viewport() and event.type() == QtCore.QEvent.Type.Wheel:
            # Forward wheel events to our wheelEvent handler
            wheel_event = event
            self.wheelEvent(wheel_event)
            return True
        return super().eventFilter(obj, event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._pixmap_item and self._zoom == 0:
            self.fitInView(self._pixmap_item, QtCore.Qt.AspectRatioMode.KeepAspectRatio)



class CollapsibleSection(QtWidgets.QWidget):
    """A simple collapsible container with a header toggle."""

    toggled = QtCore.pyqtSignal(bool)

    def __init__(self, title: str, parent: Optional[QtWidgets.QWidget] = None, *, expanded: bool = True, with_checkbox: bool = False) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#0a0a0a"))
        self.setPalette(palette)
        
        # Create header container
        header_widget = QtWidgets.QWidget(self)
        header_widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        header_widget.setAutoFillBackground(True)
        header_palette = header_widget.palette()
        header_palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#0a0a0a"))
        header_widget.setPalette(header_palette)
        header_layout = QtWidgets.QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)
        
        # Optional checkbox
        self._checkbox: Optional[QtWidgets.QCheckBox] = None
        if with_checkbox:
            self._checkbox = QtWidgets.QCheckBox(header_widget)
            self._checkbox.setStyleSheet("QCheckBox { background-color: #0a0a0a; border: none; }")
            header_layout.addWidget(self._checkbox)
        
        self._toggle_button = QtWidgets.QToolButton(header_widget)
        self._toggle_button.setStyleSheet('QToolButton { border: none; font-weight: bold; background-color: #0a0a0a; }')
        self._toggle_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle_button.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow)
        self._toggle_button.setText(title)
        # Make the title bigger
        button_font = self._toggle_button.font()
        button_font.setPointSize(button_font.pointSize() + 2)
        button_font.setBold(True)
        self._toggle_button.setFont(button_font)
        self._toggle_button.setCheckable(True)
        self._toggle_button.setChecked(expanded)
        self._toggle_button.clicked.connect(self._on_toggled)
        header_layout.addWidget(self._toggle_button)
        header_layout.addStretch()

        self._content = QtWidgets.QFrame(self)
        self._content.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._content.setStyleSheet("QFrame { border: none; background: transparent; }")
        self._content.setVisible(expanded)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(header_widget)
        layout.addWidget(self._content)

    def setContentLayout(self, content_layout: QtWidgets.QLayout) -> None:
        """Attach a layout to the collapsible content area."""
        # Remove any existing layout
        old_layout = self._content.layout()
        if old_layout is not None:
            QtWidgets.QWidget().setLayout(old_layout)
        self._content.setLayout(content_layout)

    def _on_toggled(self) -> None:
        expanded = self._toggle_button.isChecked()
        self._toggle_button.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow)
        self._content.setVisible(expanded)
        self.toggled.emit(expanded)


class ImageEditorWidget(QtWidgets.QWidget):

    def __init__(self, parent: QtWidgets.QWidget, app: "FracStackWindow"):
        super().__init__(parent)
        self.app = app
        self.original_image: Optional[np.ndarray] = None
        self.processed_image: Optional[np.ndarray] = None
        self.current_stats: Optional[Dict[str, object]] = None
        self.preview_modes: "OrderedDict[str, Optional[str]]" = OrderedDict([("Editor", None)])
        self.current_preview_mode = "Editor"
        self._preview_worker_running = False
        self._pending_preview_update = False
        self._threshold_values: Dict[QtWidgets.QAbstractButton, str] = {}
        self.batch_items: List[Dict[str, object]] = []
        self.current_batch_index = 0
        self.stats_data: Dict[int, Dict[str, object]] = {}
        self.analysis_outputs: Dict[int, Dict[str, str]] = {}
        self._stats_images: Dict[int, Dict[str, str]] = {}
        self._is_batch_mode = False
        self._variant_view_mode = "original"
        self._jitter_highlight_indices: Set[int] = set()
        self._tile_highlight_indices: Set[int] = set()
        self._jitter_highlight_order: List[int] = []
        self._tile_highlight_order: List[int] = []
        self.jitter_histogram_path: Optional[str] = None
        self.tile_histogram_path: Optional[str] = None
        self._jitter_hist_label = "Jitter Histograms"
        self._jitter_preview_label = "Generated Jitters"
        self._tile_hist_label = "Tile Histograms"
        self._tile_preview_label = "Generated Tiles"

        # Enable keyboard focus for arrow key navigation
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

        self._build_ui()
        self._refresh_preview_row_options()
        self._reset_stats_display()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Handle keyboard navigation for switching between images and preview modes."""
        key = event.key()

        if key in (QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_Down):
            step = -1 if key == QtCore.Qt.Key.Key_Up else 1
            if self._step_preview_mode(step):
                event.accept()
                return

        if self._is_batch_mode and len(self.batch_items) > 1:
            variant_indices = self._get_variant_navigation_indices()
            if not variant_indices and self._variant_view_mode == "original":
                variant_indices = list(range(len(self.batch_items)))
            if key in (QtCore.Qt.Key.Key_Left, QtCore.Qt.Key.Key_Right) and len(variant_indices) > 1:
                previous_mode = self.current_preview_mode
                step = -1 if key == QtCore.Qt.Key.Key_Left else 1
                new_index = self._step_variant_index(self.current_batch_index, variant_indices, step)
                if new_index is not None:
                    self._assign_current_entry(new_index)
                    self._restore_preview_mode(previous_mode)
                    self._update_preview_row()
                    event.accept()
                    return

        super().keyPressEvent(event)

    def _get_variant_navigation_indices(self) -> List[int]:
        return self._get_variant_indices()

    @staticmethod
    def _step_variant_index(current: int, indices: List[int], step: int) -> Optional[int]:
        if not indices:
            return None
        try:
            position = indices.index(current)
        except ValueError:
            position = 0
        new_pos = (position + step) % len(indices)
        return indices[new_pos]

    def _build_ui(self) -> None:
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(10)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, self)
        layout.addWidget(splitter)
        # Create scroll area for controls panel
        controls_scroll = QtWidgets.QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        controls_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        controls_scroll.setMinimumWidth(150)
        controls_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        splitter.addWidget(controls_scroll)
        
        # Create content widget for scroll area
        self.controls_widget = QtWidgets.QWidget()
        self.controls_widget.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        controls_scroll.setWidget(self.controls_widget)
        
        controls_layout = QtWidgets.QVBoxLayout(self.controls_widget)
        controls_layout.setSpacing(12)
        self._build_loading_section(controls_layout)
        self._build_threshold_section(controls_layout)
        self._build_misc_controls(controls_layout)
        self._build_stats_panel(controls_layout)
        controls_layout.addStretch(1)
        self.preview_widget = QtWidgets.QWidget()
        splitter.addWidget(self.preview_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        preview_layout = QtWidgets.QVBoxLayout(self.preview_widget)
        preview_layout.setContentsMargins(0, 12, 0, 0)
        preview_layout.setSpacing(6)
        header_layout = QtWidgets.QHBoxLayout()
        header_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop)
        title_label = QtWidgets.QLabel("Image Preview")
        title_font = title_label.font()
        title_font.setPointSize(title_font.pointSize() + 4)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        title_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop)
        header_layout.addWidget(title_label, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        # Add some spacing between title and tabs
        spacer = QtWidgets.QWidget()
        spacer.setFixedWidth(20)
        header_layout.addWidget(spacer)
        self.preview_tabs = QtWidgets.QTabBar()
        self.preview_tabs.setMovable(False)
        self.preview_tabs.setExpanding(False)  # Don't expand - fixed size
        self.preview_tabs.setDrawBase(False)
        self.preview_tabs.setElideMode(QtCore.Qt.TextElideMode.ElideNone)  # Don't elide text
        self.preview_tabs.setUsesScrollButtons(False)  # Don't use scroll buttons
        self.preview_tabs.setFixedHeight(20)  # Fixed height for the entire tab bar
        self.preview_tabs.setStyleSheet("""
            QTabBar {
                font-size: 12px;
                border: none;
                background: transparent;
            }
            QTabBar::tab {
                height: 18px;
                padding: 2px 12px;
                min-height: 18px;
                max-height: 18px;
                font-size: 12px;
                background-color: #000000;
                color: #d0d0d0;
                border-left: 2px solid #4a4a4a;
                border-bottom: 1px solid #4a4a4a;
                border-top: none;
                border-right: none;
                margin-right: 0px;
                margin-left: 0px;
                border-radius: 0px;
            }
            QTabBar::tab:selected {
                background-color: #2a2a2a;
                border-bottom: 1px solid #2a2a2a;
            }
            QTabBar::tab:hover {
                background-color: #0a0a0a;
            }
            QTabBar::tab:!selected {
                border-bottom: 1px solid #4a4a4a;
            }
        """)
        self.preview_tabs.currentChanged.connect(self._on_preview_tab_changed)
        header_layout.addWidget(self.preview_tabs, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        header_layout.addStretch(1)
        self.variant_toggle = QtWidgets.QToolButton()
        self.variant_toggle.setIcon(self._create_variant_icon())
        self.variant_toggle.setToolTip("Select preview source")
        self.variant_toggle.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.variant_toggle.setVisible(True)
        self._init_variant_menu()
        header_layout.addWidget(self.variant_toggle, 0, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignTop)
        self.variant_mode_label = QtWidgets.QLabel()
        self.variant_mode_label.setStyleSheet("QLabel { color: #d0d0d0; font-size: 14px; font-weight: 600; padding-left: 6px; }")
        self._update_variant_mode_label()
        header_layout.addWidget(self.variant_mode_label, 0, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self._refresh_preview_tabs()
        preview_layout.addLayout(header_layout)

        # Add preview row for batch mode
        self.preview_row_container = QtWidgets.QWidget()
        self.preview_row_container.setVisible(False)  # Initially hidden
        self.preview_row_container.setFixedHeight(100)
        self.preview_row_container.setStyleSheet("background-color: #1a1a1a;")
        
        preview_row_layout = QtWidgets.QVBoxLayout(self.preview_row_container)
        preview_row_layout.setContentsMargins(5, 5, 5, 5)
        preview_row_layout.setSpacing(2)
        
        # Figure type selector for preview row
        row_header = QtWidgets.QHBoxLayout()
        preview_label = QtWidgets.QLabel("Preview:")
        preview_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        row_header.addWidget(preview_label)
        
        self.preview_row_combo = QtWidgets.QComboBox()
        self.preview_row_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.preview_row_combo.setMinimumContentsLength(0)
        self.preview_row_combo.addItems(["Editor", "Result", "Scaling Plot", "Object Outlines", "Object Size Histogram"])
        self.preview_row_combo.currentTextChanged.connect(self._on_preview_row_type_changed)
        row_header.addWidget(self.preview_row_combo)
        row_header.addStretch()
        preview_row_layout.addLayout(row_header)
        
        # Scrollable preview row
        self.preview_row_scroll = QtWidgets.QScrollArea()
        self.preview_row_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.preview_row_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.preview_row_scroll.setFixedHeight(85)
        self.preview_row_scroll.setWidgetResizable(True)
        self.preview_row_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.preview_row_scroll.setStyleSheet(
            """
            QScrollArea {
                background-color: #1a1a1a;
                border: none;
            }
            QScrollBar:horizontal {
                height: 14px;
                background: #0e0e0e;
                margin: 2px 20px 2px 20px;
                border-radius: 6px;
            }
            QScrollBar::handle:horizontal {
                background: #5f5f5f;
                border-radius: 6px;
                min-width: 30px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #8f8f8f;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: none;
                width: 0px;
                height: 0px;
            }
            """
        )

        self.preview_row_widget = QtWidgets.QWidget()
        self.preview_row_layout = QtWidgets.QHBoxLayout(self.preview_row_widget)
        self.preview_row_layout.setContentsMargins(5, 5, 5, 5)
        self.preview_row_layout.setSpacing(5)
        self.preview_row_layout.addStretch()
        
        self.preview_row_scroll.setWidget(self.preview_row_widget)
        preview_row_layout.addWidget(self.preview_row_scroll)

        preview_layout.addWidget(self.preview_row_container)
        self.preview_stack = QtWidgets.QStackedWidget(self.preview_widget)
        preview_layout.addWidget(self.preview_stack, 1)
        single_container = QtWidgets.QWidget()
        single_layout = QtWidgets.QVBoxLayout(single_container)
        single_layout.setContentsMargins(0, 0, 0, 0)
        single_layout.setSpacing(6)
        self.preview_view = PanZoomGraphicsView(single_container)
        single_layout.addWidget(self.preview_view, 1)
        self.preview_info_label = QtWidgets.QLabel("")
        self.preview_info_label.setStyleSheet(
            "QLabel { color: #9efc96; font-size: 11px; padding: 2px 4px; border: none; }"
        )
        self.preview_info_label.setVisible(False)
        single_layout.addWidget(self.preview_info_label)
        self.preview_stack.addWidget(single_container)
        self.preview_stack.setCurrentIndex(0)

    def _build_loading_section(self, layout: QtWidgets.QVBoxLayout) -> None:
        # Create title label with bold, larger font
        title_label = QtWidgets.QLabel("Image Loading")
        title_font = title_label.font()
        title_font.setPointSize(title_font.pointSize() + 4)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        layout.addWidget(title_label)
        group = QtWidgets.QGroupBox()
        group_layout = QtWidgets.QVBoxLayout(group)
        group_layout.setSpacing(6)
        self.path_edit = QtWidgets.QLineEdit()
        self.path_edit.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.path_edit.setMaximumWidth(300)
        # Set default path to fracstack.ico
        default_image_path = os.path.join(os.path.dirname(__file__), "icons", "fracstack.ico")
        if os.path.exists(default_image_path):
            self.path_edit.setText(default_image_path)
        else:
            self.path_edit.setPlaceholderText("Select an image file...")
        group_layout.addWidget(self.path_edit)
        self.app.register_path_field(self.path_edit)
        button_row = QtWidgets.QHBoxLayout()
        select_image_btn = QtWidgets.QPushButton("Select Image")
        select_image_btn.clicked.connect(self.app.browse_for_image)
        button_row.addWidget(select_image_btn)
        batch_btn = QtWidgets.QPushButton("Select Batch")
        batch_btn.clicked.connect(self._select_batch_directory)
        button_row.addWidget(batch_btn)
        button_row.addStretch(1)
        group_layout.addLayout(button_row)
        self.loading_label = QtWidgets.QLabel("Ready")
        self.loading_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.loading_progress_bar = QtWidgets.QProgressBar()
        self.loading_progress_bar.setVisible(False)
        self.loading_progress_bar.setRange(0, 100)
        self.loading_progress_bar.setValue(0)
        self.loading_progress_bar.setTextVisible(True)
        
        # Create cancel button for aborting operations
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel_current_operation)
        self.cancel_button.setVisible(False)  # Initially hidden
        self.cancel_button.setStyleSheet("QPushButton { background-color: #cc5555; color: white; font-weight: bold; border: none; }")
        
        frame = QtWidgets.QFrame()
        frame.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        frame.setStyleSheet("QFrame { background-color: #1a1a1a; border: 5px solid #4a4a4a; }")
        frame_layout = QtWidgets.QVBoxLayout(frame)
        frame_layout.setContentsMargins(6, 6, 6, 6)
        frame_layout.addWidget(self.loading_label)
        frame_layout.addWidget(self.loading_progress_bar)
        frame_layout.addWidget(self.cancel_button)
        group_layout.addWidget(frame)
        self.app.register_loading_label(self.loading_label)
        self.app.register_loading_progress_bar(self.loading_progress_bar)
        self.app.register_cancel_button(self.cancel_button)
        layout.addWidget(group)

    def _cancel_current_operation(self) -> None:
        """Cancel the currently running operation."""
        self.app.cancel_current_operation()

    def _select_batch_directory(self) -> None:
        start_dir = os.path.dirname((self.path_edit.text().strip())) if self.path_edit and (self.path_edit.text().strip()) else os.getcwd()
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select image folder", start_dir)
        if folder:
            self.load_batch_from_directory(folder)

    def load_batch_from_directory(self, folder: str) -> None:
        if not os.path.isdir(folder):
            self.app.log_message("Invalid folder selected")
            return
        valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}
        candidates = []
        for name in sorted(os.listdir(folder)):
            full_path = os.path.join(folder, name)
            if os.path.isfile(full_path) and os.path.splitext(name)[1].lower() in valid_exts:
                candidates.append(full_path)
        if not candidates:
            self.app.log_message("No supported image files found in the selected folder")
            return
        self.app.show_loading("Loading batch images...")
        items: List[Dict[str, object]] = []
        had_errors = False
        for path in candidates:
            try:
                image = io.imread(path)
                if image.ndim == 3:
                    image = image.mean(axis=2)
                items.append(self._create_batch_item(path, image.astype(np.float64)))
            except Exception as exc:
                had_errors = True
                self.app.log_message(f"Failed to load {os.path.basename(path)}: {exc}")
        self.app.hide_loading()
        if not items:
            self.app.log_message("Unable to load any images from the selected folder")
            return
        self._set_batch_items(items)
        if had_errors:
            self.app.log_message("Some images failed to load; continuing with the rest")
        self.path_edit.setText(items[0]["path"])  # show first image path
        self._initialize_thresholds_from_image(items[0]["original"], update_field=True)
        self._start_update_preview()

    def _create_batch_item(self, path: str, image: np.ndarray) -> Dict[str, object]:
        return {
            "path": path,
            "original": image,
            "processed": None,
            "preview_path": None,
            "stats": None,
            "analysis_dir": None,
            "analysis_base": None,
            "analysis_params": {"fine": None, "coarse": None},
            "analysis_parent": None,
            "object_labels_path": None,
            "jitter_metadata": None,
        }

    def _set_batch_items(self, items: List[Dict[str, object]]) -> None:
        self.batch_items = items
        if hasattr(self.app, "clear_per_image_params_snapshot"):
            self.app.clear_per_image_params_snapshot()
        self.analysis_outputs.clear()
        self._stats_images.clear()
        self.stats_data.clear()
        self.current_batch_index = 0 if items else -1
        self._is_batch_mode = len(items) > 1
        if items:
            self.original_image = items[0]["original"]
            self.processed_image = items[0]["processed"]
        else:
            self.original_image = None
            self.processed_image = None
        self._update_preview_mode()
        self._update_stats_selector_options()
        self._reset_stats_display()
        self._update_preview_row()
        self._variant_view_mode = "original"
        self._update_variant_menu_checked_state()
        self._update_variant_menu_actions()
        self._jitter_highlight_indices.clear()
        self._tile_highlight_indices.clear()
        self._jitter_highlight_order.clear()
        self._tile_highlight_order.clear()
        self.jitter_histogram_path = None
        self.tile_histogram_path = None
        self._update_variant_mode_label()
        if items:
            self._assign_current_entry(0)

    def _snapshot_batch_analysis_state(self) -> Dict[int, Dict[str, object]]:
        """Capture analysis paths and stats keyed by the underlying batch item identity."""
        snapshot: Dict[int, Dict[str, object]] = {}
        for idx, entry in enumerate(self.batch_items):
            entry_id = id(entry)
            state: Dict[str, object] = {}
            outputs = self.analysis_outputs.get(idx)
            if isinstance(outputs, dict) and outputs:
                state["analysis_outputs"] = dict(outputs)
            stats_images = self._stats_images.get(idx)
            if isinstance(stats_images, dict) and stats_images:
                state["stats_images"] = dict(stats_images)
            stats = self.stats_data.get(idx)
            if isinstance(stats, dict) and stats:
                state["stats_data"] = dict(stats)
            elif stats is not None:
                state["stats_data"] = stats
            if state:
                snapshot[entry_id] = state
        return snapshot

    def _restore_batch_analysis_state(self, snapshot: Dict[int, Dict[str, object]]) -> None:
        """Reapply captured analysis outputs/stats after the batch list has been rebuilt."""
        if not snapshot:
            return
        for idx, entry in enumerate(self.batch_items):
            entry_id = id(entry)
            state = snapshot.get(entry_id)
            if not state:
                continue
            outputs = state.get("analysis_outputs")
            if isinstance(outputs, dict):
                self.analysis_outputs[idx] = dict(outputs)
            elif outputs:
                self.analysis_outputs[idx] = outputs
            stats_images = state.get("stats_images")
            if isinstance(stats_images, dict):
                self._stats_images[idx] = dict(stats_images)
            elif stats_images:
                self._stats_images[idx] = stats_images
            stats = state.get("stats_data")
            if isinstance(stats, dict):
                self.stats_data[idx] = dict(stats)
            elif stats is not None:
                self.stats_data[idx] = stats

    def _assign_current_entry(self, index: int) -> None:
        if index < 0 or index >= len(self.batch_items):
            return
        previous_index = self.current_batch_index if 0 <= self.current_batch_index < len(self.batch_items) else None
        if previous_index is not None and previous_index != index:
            self._capture_current_analysis_params(previous_index)
        self.current_batch_index = index
        entry = self.batch_items[index]
        self.original_image = entry.get("original")
        self.processed_image = entry.get("processed")
        self._rebuild_preview_tabs_for_index(index)
        if self.path_edit:
            self.path_edit.setText(entry.get("path", ""))
        self._update_stats_selector_selection()
        self._display_stats_for_index(index)
        self._update_preview_row()
        self._apply_analysis_params(index)
        
        # Show the current preview mode image at full resolution
        if self.current_preview_mode in self.preview_modes:
            self._apply_preview_mode(self.current_preview_mode)

    def _ensure_analysis_params(self, index: int) -> Dict[str, Optional[int]]:
        if index < 0 or index >= len(self.batch_items):
            return {"fine": None, "coarse": None}
        entry = self.batch_items[index]
        params = entry.get("analysis_params")
        if not isinstance(params, dict):
            params = {"fine": None, "coarse": None}
            entry["analysis_params"] = params
        else:
            params.setdefault("fine", None)
            params.setdefault("coarse", None)
        return params

    @staticmethod
    def _normalize_analysis_value(value: Optional[object]) -> Optional[int]:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        if math.isnan(numeric):
            return None
        converted = int(numeric)
        return converted or None

    def _set_analysis_params(self, index: int, fine: Optional[object], coarse: Optional[object]) -> None:
        if index < 0 or index >= len(self.batch_items):
            return
        params = self._ensure_analysis_params(index)
        params["fine"] = self._normalize_analysis_value(fine)
        params["coarse"] = self._normalize_analysis_value(coarse)

    def _capture_current_analysis_params(self, index: int) -> None:
        if index < 0 or index >= len(self.batch_items):
            return
        if self.app.is_unified_analysis_enabled():
            return
        fine_widget = getattr(self.app, "min_input", None)
        coarse_widget = getattr(self.app, "max_input", None)
        if fine_widget is None or coarse_widget is None:
            return
        fine_text = fine_widget.text() if callable(getattr(fine_widget, "text", None)) else None
        coarse_text = coarse_widget.text() if callable(getattr(coarse_widget, "text", None)) else None
        fine_arg = fine_text.strip() if isinstance(fine_text, str) and fine_text.strip() else None
        coarse_arg = coarse_text.strip() if isinstance(coarse_text, str) and coarse_text.strip() else None
        self._set_analysis_params(index, fine_arg, coarse_arg)

    def _apply_analysis_params(self, index: int) -> None:
        if index < 0 or index >= len(self.batch_items):
            return
        if self.app.is_unified_analysis_enabled():
            params = self.app.get_unified_analysis_params()
            self.app.update_scale_cutoffs(params.get("fine"), params.get("coarse"))
            return
        params = self._ensure_analysis_params(index)
        self.app.update_scale_cutoffs(params.get("fine"), params.get("coarse"))


    def store_current_analysis_params(self, fine: Optional[int], coarse: Optional[int]) -> None:
        if self.app.is_unified_analysis_enabled():
            return

        if self.current_batch_index < 0 or self.current_batch_index >= len(self.batch_items):
            return
        self._set_analysis_params(self.current_batch_index, fine, coarse)

    def apply_unified_analysis_params(self, fine: Optional[int], coarse: Optional[int]) -> None:
        """Apply the current unified parameters to all batch items."""
        if not self.batch_items:
            return
        for idx in range(len(self.batch_items)):
            self._set_analysis_params(idx, fine, coarse)

    def snapshot_analysis_params(self) -> Dict[int, Dict[str, Optional[int]]]:
        snapshot: Dict[int, Dict[str, Optional[int]]] = {}
        for idx in range(len(self.batch_items)):
            params = self._ensure_analysis_params(idx)
            snapshot[idx] = {
                "fine": params.get("fine"),
                "coarse": params.get("coarse"),
            }
        return snapshot

    def restore_analysis_params(self, saved: Dict[int, Dict[str, Optional[int]]]) -> None:
        if not isinstance(saved, dict):
            self.on_unified_analysis_mode_changed(False)
            return
        for idx, values in saved.items():
            if not isinstance(idx, int) or not (0 <= idx < len(self.batch_items)):
                continue
            params = self._ensure_analysis_params(idx)
            fine = self._normalize_analysis_value(values.get("fine"))
            coarse = self._normalize_analysis_value(values.get("coarse"))
            params["fine"] = fine
            params["coarse"] = coarse
            self.batch_items[idx]["analysis_params"] = {"fine": fine, "coarse": coarse}
        if not self.batch_items:
            return
        if self.current_batch_index >= len(self.batch_items):
            self.current_batch_index = len(self.batch_items) - 1
        self.on_unified_analysis_mode_changed(False)


    def on_unified_analysis_mode_changed(self, enabled: bool) -> None:
        if not enabled:
            index = self.current_batch_index if self.current_batch_index >= 0 else 0
            self._apply_analysis_params(index)

    def _on_preview_row_type_changed(self, figure_type: str) -> None:
        """Handle changes to the preview row figure type."""
        self._update_preview_row()
        # Also update the main view to show the current figure type
        self.select_preview_mode(figure_type)
        
    def _on_preview_row_item_clicked(self, index: int) -> None:
        """Handle clicks on preview row items."""
        if 0 <= index < len(self.batch_items):
            self._assign_current_entry(index)
            # Also switch to the current preview row figure type
            if hasattr(self, "preview_row_combo"):
                current_figure_type = self.preview_row_combo.currentText()
                if current_figure_type != "Editor":
                    self.select_preview_mode(current_figure_type)
            
    def _update_preview_row(self) -> None:
        """Update the preview row with thumbnails based on current figure type."""
        if not hasattr(self, "preview_row_layout"):
            return

        # Clear existing thumbnail items (but keep the stretch at the end)
        items_to_remove = []
        for i in range(self.preview_row_layout.count()):
            item = self.preview_row_layout.itemAt(i)
            if item and item.widget():
                items_to_remove.append(item.widget())
                
        for widget in items_to_remove:
            widget.setParent(None)

        if not self.batch_items:
            return

        if not hasattr(self, "preview_row_combo"):
            return
            
        figure_type = self.preview_row_combo.currentText()
        if figure_type not in self.preview_modes:
            if self.current_preview_mode in self.preview_modes:
                figure_type = self.current_preview_mode
            elif self.preview_modes:
                figure_type = next(iter(self.preview_modes))
            else:
                figure_type = "Editor"
            index = self.preview_row_combo.findText(figure_type)
            if index >= 0 and self.preview_row_combo.currentIndex() != index:
                self.preview_row_combo.blockSignals(True)
                self.preview_row_combo.setCurrentIndex(index)
                self.preview_row_combo.blockSignals(False)

        # Add thumbnail items before the stretch
        variant_indices = self._get_variant_indices()
        for idx in variant_indices:
            item = self.batch_items[idx]
            thumbnail = self._create_preview_thumbnail(item, idx, figure_type)
            if thumbnail:
                insert_index = max(0, self.preview_row_layout.count() - 1)
                self.preview_row_layout.insertWidget(insert_index, thumbnail)
        self._update_variant_menu_actions()

    def _set_variant_view_mode(self, mode: str) -> None:
        if mode not in {"original", "jitter", "tile"}:
            return
        if mode == "jitter" and not self._has_jitter_items():
            self.app.log_message("No jittered images available to display.")
            self._update_variant_menu_checked_state()
            return
        if mode == "tile" and not self._has_tile_items():
            self.app.log_message("No tiled images available to display.")
            self._update_variant_menu_checked_state()
            return
        if mode == self._variant_view_mode:
            self._update_variant_menu_checked_state()
            return
        self._variant_view_mode = mode
        self._update_variant_menu_checked_state()
        variant_indices = self._get_variant_indices()
        if variant_indices:
            if self.current_batch_index not in variant_indices:
                self._assign_current_entry(variant_indices[0])
            else:
                self._rebuild_preview_tabs_for_index(self.current_batch_index)
        else:
            if mode != "original":
                self._variant_view_mode = "original"
                self._update_variant_menu_checked_state()
                self.app.log_message("Reverting to original images view.")
        self._refresh_preview_row_options()
        self._update_preview_row()

    def _get_variant_indices(self, mode: Optional[str] = None) -> List[int]:
        if mode is None:
            mode = self._variant_view_mode
        indices: List[int] = []
        if mode == "original":
            for idx, item in enumerate(self.batch_items):
                if not self._is_generated_item(item):
                    indices.append(idx)
        elif mode == "jitter":
            for idx, item in enumerate(self.batch_items):
                if self._is_jitter_item(item):
                    indices.append(idx)
            if indices and self._jitter_highlight_indices:
                highlight = self._jitter_highlight_indices
                indices.sort(key=lambda idx: (0 if idx in highlight else 1, idx))
        elif mode == "tile":
            for idx, item in enumerate(self.batch_items):
                if self._is_tile_item(item):
                    indices.append(idx)
            if indices and self._tile_highlight_indices:
                highlight = self._tile_highlight_indices
                indices.sort(key=lambda idx: (0 if idx in highlight else 1, idx))
        return indices

    def _update_variant_menu_actions(self) -> None:
        has_jitter = self._has_jitter_items()
        if hasattr(self, "variant_jitter_action"):
            self.variant_jitter_action.setEnabled(has_jitter)
            if not has_jitter and self._variant_view_mode == "jitter":
                self._variant_view_mode = "original"
                self._update_variant_menu_checked_state()
        if hasattr(self, "variant_tile_action"):
            has_tile = self._has_tile_items()
            self.variant_tile_action.setEnabled(has_tile)
            if not has_tile and self._variant_view_mode == "tile":
                self._variant_view_mode = "original"
                self._update_variant_menu_checked_state()

    def _update_variant_menu_checked_state(self) -> None:
        if not hasattr(self, "variant_original_action"):
            return
        actions = {
            "original": getattr(self, "variant_original_action", None),
            "jitter": getattr(self, "variant_jitter_action", None),
            "tile": getattr(self, "variant_tile_action", None),
        }
        for name, action in actions.items():
            if action is None:
                continue
            action.blockSignals(True)
            action.setChecked(name == self._variant_view_mode)
            action.blockSignals(False)
        self._update_variant_mode_label()

    def _update_variant_mode_label(self) -> None:
        if not hasattr(self, "variant_mode_label"):
            return
        mapping = {
            "original": "Original Images",
            "jitter": "Jittered Images",
            "tile": "Tiled Images",
        }
        text = mapping.get(self._variant_view_mode, "Original Images")
        self.variant_mode_label.setText(text)

    def set_jitter_highlight_indices(self, indices: Optional[Iterable[int]]) -> None:
        ordered: List[int] = []
        seen: Set[int] = set()
        if indices:
            for idx in indices:
                if isinstance(idx, int) and 0 <= idx < len(self.batch_items) and idx not in seen:
                    ordered.append(idx)
                    seen.add(idx)
        new_set = set(ordered)
        if new_set == self._jitter_highlight_indices and ordered == self._jitter_highlight_order:
            return
        self._jitter_highlight_indices = new_set
        self._jitter_highlight_order = ordered
        self._refresh_preview_row_options()
        self._update_preview_row()
        self._set_preview_info_text("")

    def _set_preview_info_text(self, text: str) -> None:
        if hasattr(self, "preview_info_label"):
            self.preview_info_label.setText(text or "")
            self.preview_info_label.setVisible(bool(text))

    def get_jitter_highlight_indices(self) -> Set[int]:
        return set(self._jitter_highlight_indices)

    def get_jitter_highlight_ordered_indices(self) -> List[int]:
        return list(self._jitter_highlight_order)

    def has_jitter_highlights(self) -> bool:
        return bool(self._jitter_highlight_indices)

    def set_tile_highlight_indices(self, indices: Optional[Iterable[int]]) -> None:
        ordered: List[int] = []
        seen: Set[int] = set()
        if indices:
            for idx in indices:
                if isinstance(idx, int) and 0 <= idx < len(self.batch_items) and idx not in seen:
                    ordered.append(idx)
                    seen.add(idx)
        new_set = set(ordered)
        if new_set == self._tile_highlight_indices and ordered == self._tile_highlight_order:
            return
        self._tile_highlight_indices = new_set
        self._tile_highlight_order = ordered
        self._refresh_preview_row_options()
        self._update_preview_row()
        self._set_preview_info_text("")

    def get_tile_highlight_indices(self) -> Set[int]:
        return set(self._tile_highlight_indices)

    def get_tile_highlight_ordered_indices(self) -> List[int]:
        return list(self._tile_highlight_order)

    def has_tile_highlights(self) -> bool:
        return bool(self._tile_highlight_indices)

    def has_original_items(self) -> bool:
        return any(not self._is_generated_item(item) for item in self.batch_items)

    def has_tile_items(self) -> bool:
        return self._has_tile_items()

    def has_jitter_items(self) -> bool:
        return self._has_jitter_items()

    def is_jitter_index(self, index: int) -> bool:
        if not isinstance(index, int):
            return False
        if 0 <= index < len(self.batch_items):
            return self._is_jitter_item(self.batch_items[index])
        return False

    def is_tile_index(self, index: int) -> bool:
        if not isinstance(index, int):
            return False
        if 0 <= index < len(self.batch_items):
            return self._is_tile_item(self.batch_items[index])
        return False

    def _has_jitter_items(self) -> bool:
        return any(self._is_jitter_item(item) for item in self.batch_items)

    def _has_tile_items(self) -> bool:
        return any(self._is_tile_item(item) for item in self.batch_items)

    @staticmethod
    def _is_jitter_item(item: Dict[str, object]) -> bool:
        metadata = item.get("jitter_metadata")
        return isinstance(metadata, dict) and metadata.get("role") == "jittered"

    @staticmethod
    def _is_tile_item(item: Dict[str, object]) -> bool:
        metadata = item.get("tile_metadata")
        return isinstance(metadata, dict) and metadata.get("role") == "rearranged"

    @staticmethod
    def _is_generated_item(item: Dict[str, object]) -> bool:
        return (
            ImageEditorWidget._is_jitter_item(item)
            or ImageEditorWidget._is_tile_item(item)
        )

    def _resolve_base_source_path(self, index: int) -> Optional[str]:
        if not (0 <= index < len(self.batch_items)):
            return None
        item = self.batch_items[index]
        generated_from = item.get("generated_from")
        if isinstance(generated_from, str) and generated_from:
            return generated_from
        jitter_meta = item.get("jitter_metadata")
        if isinstance(jitter_meta, dict):
            source_path = jitter_meta.get("source_path")
            if isinstance(source_path, str) and source_path:
                return source_path
        tile_meta = item.get("tile_metadata")
        if isinstance(tile_meta, dict):
            source_path = tile_meta.get("source_path")
            if isinstance(source_path, str) and source_path:
                return source_path
        path = item.get("path")
        return path if isinstance(path, str) and path else None

    def _resolve_base_index(self, index: int) -> Optional[int]:
        if not (0 <= index < len(self.batch_items)):
            return None
        source_path = self._resolve_base_source_path(index)
        if not source_path:
            return index
        for idx, candidate in enumerate(self.batch_items):
            if self._is_generated_item(candidate):
                continue
            candidate_path = candidate.get("path")
            if isinstance(candidate_path, str) and candidate_path == source_path:
                return idx
        if not self._is_generated_item(self.batch_items[index]):
            return index
        return None

    def set_jitter_histogram_path(self, path: Optional[str]) -> None:
        if path and os.path.exists(path):
            self.jitter_histogram_path = path
        else:
            self.jitter_histogram_path = None
        if self._variant_view_mode == "jitter":
            index = self.current_batch_index if self.current_batch_index >= 0 else 0
            self._rebuild_preview_tabs_for_index(index, include_analysis=True)
        self._update_variant_menu_actions()

    def set_tile_histogram_path(self, path: Optional[str]) -> None:
        if path and os.path.exists(path):
            self.tile_histogram_path = path
        else:
            self.tile_histogram_path = None
        if self._variant_view_mode == "tile":
            index = self.current_batch_index if self.current_batch_index >= 0 else 0
            self._rebuild_preview_tabs_for_index(index, include_analysis=True)
        self._update_variant_menu_actions()
                
    def _create_preview_thumbnail(self, item: Dict[str, object], index: int, figure_type: str) -> Optional[QtWidgets.QWidget]:
        """Create a small thumbnail for the preview row."""
        path = item.get("path", "")

        # Resolve thumbnail image per item/index (not from current preview tab state).
        image_path: Optional[str] = None
        if figure_type in {"Editor", self._jitter_preview_label, self._tile_preview_label}:
            image_path = item.get("preview_path")
        elif figure_type == self._jitter_hist_label:
            image_path = self.jitter_histogram_path
        elif figure_type == self._tile_hist_label:
            image_path = self.tile_histogram_path
        else:
            outputs = self.analysis_outputs.get(index, {})
            image_path = outputs.get(figure_type)
            if not image_path:
                per_dir = item.get("analysis_dir")
                base = item.get("analysis_base")
                if isinstance(per_dir, str) and isinstance(base, str):
                    image_path = self._find_alternative_output(per_dir, base, figure_type)
        if not image_path and hasattr(self, "preview_modes"):
            image_path = self.preview_modes.get(figure_type)
            
        # Create thumbnail widget
        thumbnail = QtWidgets.QWidget()
        thumbnail.setFixedSize(50, 50)
        thumbnail.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        
        highlighted = False
        if self._variant_view_mode == "jitter":
            highlighted = index in self._jitter_highlight_indices
        elif self._variant_view_mode == "tile":
            highlighted = index in self._tile_highlight_indices
        if index == self.current_batch_index and highlighted:
            thumbnail.setStyleSheet("background-color: #264226; border: 2px solid #4cff4c;")
        elif highlighted:
            thumbnail.setStyleSheet("background-color: #1a2d1a; border: 2px solid #3dd13d;")
        elif index == self.current_batch_index:
            thumbnail.setStyleSheet("background-color: #4a4a4a; border: 2px solid #ffffff;")
        else:
            thumbnail.setStyleSheet("background-color: #2a2a2a; border: 1px solid #555;")
            
        layout = QtWidgets.QVBoxLayout(thumbnail)
        layout.setContentsMargins(2, 2, 2, 2)
        
        # Image label
        image_label = QtWidgets.QLabel()
        image_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        
        if image_path and os.path.exists(image_path):
            pixmap = QtGui.QPixmap(image_path)
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(
                    46, 46,
                    QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                    QtCore.Qt.TransformationMode.SmoothTransformation
                )
                image_label.setPixmap(scaled_pixmap)
            else:
                image_label.setText("?")
                image_label.setStyleSheet("color: #888; font-size: 8px;")
        else:
            image_label.setText("N/A")
            image_label.setStyleSheet("color: #888; font-size: 8px;")
            
        layout.addWidget(image_label)
        
        # Make clickable
        def on_click():
            self._on_preview_row_item_clicked(index)
            
        thumbnail.mousePressEvent = lambda event: on_click() if event.button() == QtCore.Qt.MouseButton.LeftButton else None
        
        return thumbnail

    def _update_preview_mode(self) -> None:
        if not hasattr(self, "preview_stack"):
            return
        if self._is_batch_mode and len(self.batch_items) > 1:
            # Show preview row for batch mode
            if hasattr(self, "preview_row_container"):
                self.preview_row_container.setVisible(True)
                self._update_preview_row()
            # Always show single image view as main view
            self.preview_stack.setCurrentIndex(0)
        else:
            # Hide preview row for single image mode
            if hasattr(self, "preview_row_container"):
                self.preview_row_container.setVisible(False)
            self.preview_stack.setCurrentIndex(0)


    def _initialize_thresholds_from_image(self, image: np.ndarray, update_field: bool = True) -> None:
        self.threshold_min = int(image.min())
        self.threshold_max = int(image.max())
        mean_val = int(image.mean())
        if update_field:
            self.threshold_input.setText(str(mean_val))
        self._sanitize_threshold_value()
        self.pixel_min_label.setText(str(self.threshold_min))
        self.pixel_max_label.setText(str(self.threshold_max))

    def _display_stats_for_index(self, index: int) -> None:
        stats = self.stats_data.get(index)
        if stats:
            self._update_stats_display(stats=stats)
        else:
            self._update_stats_display(stats=None, message="Statistics not available")

    def _on_stats_selector_changed(self, combo_index: int) -> None:
        if not hasattr(self, "stats_image_selector") or combo_index < 0:
            return
        data = self.stats_image_selector.itemData(combo_index)
        if not isinstance(data, int):
            return
        if 0 <= data < len(self.batch_items) and data != self.current_batch_index:
            if hasattr(self, "batch_list"):
                self.batch_list.blockSignals(True)
                self.batch_list.setCurrentRow(data)
                self.batch_list.blockSignals(False)
            self._assign_current_entry(data)
        else:
            self._display_stats_for_index(data)

    def _update_stats_selector_options(self) -> None:
        if not hasattr(self, "stats_image_selector"):
            return
        self.stats_image_selector.blockSignals(True)
        self.stats_image_selector.clear()
        if self._is_batch_mode and self.batch_items:
            for idx, entry in enumerate(self.batch_items):
                name = os.path.basename(entry.get("path", f"Image {idx+1}"))
                self.stats_image_selector.addItem(name, idx)
            current = self.current_batch_index if self.current_batch_index >= 0 else 0
            matching = self.stats_image_selector.findData(current)
            if matching >= 0:
                self.stats_image_selector.setCurrentIndex(matching)
            self.stats_image_selector.setVisible(True)
        else:
            self.stats_image_selector.setVisible(False)
        self.stats_image_selector.blockSignals(False)

    def _update_stats_selector_selection(self) -> None:
        if not hasattr(self, "stats_image_selector") or not self._is_batch_mode:
            return
        idx = self.stats_image_selector.findData(self.current_batch_index)
        if idx >= 0 and self.stats_image_selector.currentIndex() != idx:
            self.stats_image_selector.blockSignals(True)
            self.stats_image_selector.setCurrentIndex(idx)
            self.stats_image_selector.blockSignals(False)

    def _build_threshold_section(self, layout: QtWidgets.QVBoxLayout) -> None:
        # Add spacing above the title
        spacer = QtWidgets.QWidget()
        spacer.setFixedHeight(16)
        layout.addWidget(spacer)
        # Create title label with bold, larger font
        title_label = QtWidgets.QLabel("Thresholding")
        title_font = title_label.font()
        title_font.setPointSize(title_font.pointSize() + 2)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        layout.addWidget(title_label)
        self.stats_image_selector = QtWidgets.QComboBox()
        self.stats_image_selector.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.stats_image_selector.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.stats_image_selector.setMaximumWidth(200)
        self.stats_image_selector.currentIndexChanged.connect(self._on_stats_selector_changed)
        self.stats_image_selector.setVisible(False)
        layout.addWidget(self.stats_image_selector)
        group = QtWidgets.QGroupBox()
        group_layout = QtWidgets.QVBoxLayout(group)
        group_layout.setSpacing(3)
        self.threshold_enabled = QtWidgets.QCheckBox("Enable threshold")
        self.threshold_enabled.setChecked(True)
        self.threshold_enabled.toggled.connect(self._start_update_preview)
        group_layout.addWidget(self.threshold_enabled)
        self.threshold_type_group = QtWidgets.QButtonGroup(self)
        self._threshold_values.clear()
        radio_layout = QtWidgets.QVBoxLayout()
        for text, value in [
            ("Manual", "manual"),
            ("Auto (mean)", "auto"),
        ]:
            rb = QtWidgets.QRadioButton(text)
            self.threshold_type_group.addButton(rb)
            self._threshold_values[rb] = value
            if value == "manual":
                rb.setChecked(True)
            rb.clicked.connect(self._start_update_preview)
            radio_layout.addWidget(rb)
        group_layout.addLayout(radio_layout)
        self.threshold_min = 0
        self.threshold_max = 255
        threshold_line = QtWidgets.QHBoxLayout()
        manual_threshold_label = QtWidgets.QLabel("Manual threshold")
        manual_threshold_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        threshold_line.addWidget(manual_threshold_label)
        self.threshold_input = QtWidgets.QLineEdit("128")
        self.threshold_input.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.threshold_input.setMaximumWidth(100)
        self.threshold_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.threshold_input.editingFinished.connect(self._on_threshold_entry)
        threshold_line.addWidget(self.threshold_input)
        group_layout.addLayout(threshold_line)
        # Add pixel value range display
        pixel_range_layout = QtWidgets.QHBoxLayout()
        pixel_range_label = QtWidgets.QLabel("Pixel range:")
        pixel_range_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        pixel_range_layout.addWidget(pixel_range_label)
        self.pixel_min_label = QtWidgets.QLabel("-")
        self.pixel_min_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        self.pixel_min_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        pixel_range_layout.addWidget(self.pixel_min_label)
        pixel_to_label = QtWidgets.QLabel("to")
        pixel_to_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        pixel_range_layout.addWidget(pixel_to_label)
        self.pixel_max_label = QtWidgets.QLabel("-")
        self.pixel_max_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        self.pixel_max_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        pixel_range_layout.addWidget(self.pixel_max_label)
        group_layout.addLayout(pixel_range_layout)
        layout.addWidget(group)

    def _build_misc_controls(self, layout: QtWidgets.QVBoxLayout) -> None:
        self.invert_check = QtWidgets.QCheckBox("Invert")
        self.invert_check.toggled.connect(self._start_update_preview)
        # Add styling to match thresholding section checkboxes
        self.invert_check.setStyleSheet("""
            QCheckBox { 
                padding-left: 12px; 
                margin-left: 0px; 
                margin-top: 8px; 
                font-size: 13px; 
            }
            QCheckBox::indicator {
                width: 13px;
                height: 13px;
            }
        """)
        layout.addWidget(self.invert_check)
        self.edge_check = QtWidgets.QCheckBox("Enable edge detection")
        self.edge_check.toggled.connect(self._start_update_preview)
        # Add styling to match thresholding section checkboxes
        self.edge_check.setStyleSheet("""
            QCheckBox { 
                padding-left: 12px; 
                margin-left: 0px; 
                margin-top: 0px; 
                font-size: 13px; 
            }
            QCheckBox::indicator {
                width: 13px;
                height: 13px;
            }
        """)
        layout.addWidget(self.edge_check)
        stats_button = QtWidgets.QPushButton("Calculate statistics")
        stats_button.clicked.connect(self._start_calculate_stats)
        layout.addWidget(stats_button)
        jitter_button = QtWidgets.QPushButton("Generate jittered images")
        jitter_button.clicked.connect(self._open_jitter_dialog)
        layout.addWidget(jitter_button)
        rearrange_button = QtWidgets.QPushButton("Generate tiled images")
        rearrange_button.clicked.connect(self._open_rearrangement_dialog)
        layout.addWidget(rearrange_button)
        clear_generated_button = QtWidgets.QPushButton("Clear generated images")
        clear_generated_button.clicked.connect(self._clear_generated_images_prompt)
        layout.addWidget(clear_generated_button)

    def export_processing_settings(self) -> Dict[str, object]:
        strategy = "manual"
        for button, value in self._threshold_values.items():
            if button.isChecked():
                strategy = value
                break
        try:
            manual_value = float(self.threshold_input.text())
        except ValueError:
            manual_value = None
        return {
            "use_threshold": self.threshold_enabled.isChecked(),
            "threshold_strategy": strategy,
            "manual_value": manual_value,
            "threshold_min": self.threshold_min,
            "threshold_max": self.threshold_max,
            "use_edge": self.edge_check.isChecked(),
            "invert": self.invert_check.isChecked(),
        }

    def _build_stats_panel(self, layout: QtWidgets.QVBoxLayout) -> None:
        # Add spacing above the title
        spacer = QtWidgets.QWidget()
        spacer.setFixedHeight(6)
        layout.addWidget(spacer)
        # Create title label with bold, larger font
        title_label = QtWidgets.QLabel("Image statistics")
        title_font = title_label.font()
        title_font.setPointSize(title_font.pointSize() + 2)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        layout.addWidget(title_label)
        group = QtWidgets.QGroupBox()
        group_layout = QtWidgets.QVBoxLayout(group)
        group_layout.setSpacing(3)
        self.stats_labels: Dict[str, QtWidgets.QLabel] = {}

        def add_section(title: str, rows: Dict[str, str]) -> None:
            section_box = QtWidgets.QGroupBox(title)
            section_layout = QtWidgets.QFormLayout(section_box)
            section_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            for key, label_text in rows.items():
                label = QtWidgets.QLabel(label_text)
                label.setStyleSheet("QLabel { border: none; background: transparent; }")
                value_label = QtWidgets.QLabel("-")
                value_label.setStyleSheet("QLabel { border: none; background: transparent; }")
                value_label.setAlignment(
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
                )
                section_layout.addRow(label, value_label)
                self.stats_labels[key] = value_label
            group_layout.addWidget(section_box)
        add_section(
            "Image properties",
            {
                "dimensions": "Dimensions:",
                "total_pixels": "Total pixels:",
                "white_pixels": "White pixels:",
                "black_pixels": "Black pixels:",
            },
        )
        add_section(
            "Object analysis",
            {
                "num_objects": "Objects found:",
                "largest_object_area": "Largest area:",
                "largest_object_diameter": "Largest diameter:",
                "smallest_object_area": "Smallest area:",
                "smallest_feature_width": "Smallest feature:",
            },
        )
        self.stats_message = QtWidgets.QLabel("")
        self.stats_message.setStyleSheet("QLabel { border: none; background: transparent; }")
        self.stats_message.setWordWrap(True)
        group_layout.addWidget(self.stats_message)
        layout.addWidget(group)

    def _on_threshold_entry(self) -> None:
        self._sanitize_threshold_value()
        self._start_update_preview()

    def _sanitize_threshold_value(self) -> int:
        try:
            value = int(float(self.threshold_input.text()))
        except ValueError:
            value = self.threshold_min
        value = max(self.threshold_min, min(self.threshold_max, value))
        self.threshold_input.setText(str(value))
        return value

    def load_from_path(self, path: str) -> None:
        if not path or not os.path.exists(path):
            self.app.log_message("Invalid image path")
            return
        self.app.show_loading("Loading image...")
        try:
            image = io.imread(path)
            if image.ndim == 3:
                image = image.mean(axis=2)
            image = image.astype(np.float64)
            self.original_image = image
            self.processed_image = None
            self._initialize_thresholds_from_image(self.original_image, update_field=True)
            single_item = self._create_batch_item(path, self.original_image)
            self._set_batch_items([single_item])
            self.app.log_message(f"Loaded image: {path}")
        except Exception as exc:
            self.app.log_message(f"Error loading image: {exc}")
            self.original_image = None
            self.pixel_min_label.setText("-")
            self.pixel_max_label.setText("-")
        finally:
            self.app.hide_loading()
        if self.original_image is not None:
            self._start_update_preview()

    def _open_rearrangement_dialog(self) -> None:
        if not self.batch_items:
            self.app.log_message("Load an image before configuring rearrangements")
            return

        # Determine target entries: apply to all primary images when in batch mode,
        # otherwise just the currently selected image.
        if self._is_batch_mode:
            target_indices = [
                idx
                for idx, item in enumerate(self.batch_items)
                if not self._is_generated_item(item)
            ]
        else:
            index = self.current_batch_index if 0 <= self.current_batch_index < len(self.batch_items) else 0
            base_index = self._resolve_base_index(index)
            if base_index is None:
                self.app.log_message("No suitable base image available for tiled generation")
                return
            target_indices = [base_index]

        if not target_indices:
            self.app.log_message("No suitable images available for rearrangement")
            return

        first_entry = self.batch_items[target_indices[0]]
        original = first_entry.get("original")
        if not isinstance(original, np.ndarray):
            self.app.log_message("Image data unavailable for rearrangement")
            return

        processed_first, _display = self._apply_processing_steps(original)
        processed_first_binary = (processed_first > 0).astype(np.uint8)

        height_px, width_px = processed_first_binary.shape[:2]
        dialog = RearrangementDialog(self, (height_px, width_px))
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        config = dialog.get_result()
        if not config:
            return

        existing_iteration_map: Dict[str, int] = {}
        for item in self.batch_items:
            base_source = item.get("generated_from")
            if not base_source:
                continue
            tile_meta = item.get("tile_metadata")
            iteration = tile_meta.get("iteration") if isinstance(tile_meta, dict) else None
            if iteration is None:
                continue
            try:
                iteration_int = int(iteration)
            except (TypeError, ValueError):
                continue
            existing_iteration_map[base_source] = max(existing_iteration_map.get(base_source, 0), iteration_int)

        new_batch: List[Dict[str, object]] = []
        total_generated = 0
        summary_messages: List[str] = []
        original_current_index = self.current_batch_index
        copies = int(config.get("n", 0) or 0)
        total_expected = len(target_indices) * max(0, copies)
        progress_value = 0

        def advance_progress(amount: int = 1) -> None:
            nonlocal progress_value
            if total_expected <= 0:
                return
            progress_value = min(progress_value + amount, total_expected)
            self.app.show_loading("Generating tiled images...", progress=(progress_value, total_expected))
            QtWidgets.QApplication.processEvents()

        if total_expected > 0:
            self.app.show_loading("Generating tiled images...", progress=(0, total_expected))
        else:
            self.app.show_loading("Generating tiled images...")
        self.app.begin_operation()
        cancelled = False

        try:
            for idx, item in enumerate(self.batch_items):
                new_batch.append(item)
                if idx not in target_indices:
                    continue
                if self.app.is_cancel_requested():
                    cancelled = True
                    break

                source_original = item.get("original")
                if not isinstance(source_original, np.ndarray):
                    self.app.log_message(f"Skipping index {idx + 1}: missing original image data")
                    if total_expected > 0:
                        advance_progress(copies)
                    continue

                processed_array, _disp = self._apply_processing_steps(source_original)
                processed_binary = (processed_array > 0).astype(np.uint8)

                base_params = self._ensure_analysis_params(idx)
                cols = int(config.get("cols", 1))
                rows = int(config.get("rows", 1))
                tile_width_px = int(config.get("tile_width_px", 1))
                tile_height_px = int(config.get("tile_height_px", 1))

                if config.get("tile_mode") == "count":
                    height_px_local, width_px_local = processed_binary.shape[:2]
                    tile_width_px = max(1, math.ceil(width_px_local / max(1, cols)))
                    tile_height_px = max(1, math.ceil(height_px_local / max(1, rows)))

                try:
                    rearranged_arrays, metadata, permutations = generate_random_rearrangements(
                        processed_binary,
                        tile_height=tile_height_px,
                        tile_width=tile_width_px,
                        count=copies,
                        fill_value=0,
                        seed=config.get("seed"),
                    )
                except Exception as exc:
                    self.app.log_message(f"Unable to generate rearrangements for image {idx + 1}: {exc}")
                    if total_expected > 0:
                        advance_progress(copies)
                    continue

                fill_value_raw = np.zeros((), dtype=source_original.dtype).item() if source_original.size else 0
                raw_tiles, raw_rows, raw_cols, raw_shape = split_image_into_tiles(
                    source_original,
                    tile_height_px,
                    tile_width_px,
                    fill_value=fill_value_raw,
                )

                item["processed"] = processed_binary.copy()
                base_path = item.get("path") or f"image_{idx:03d}"
                parent_base_name = os.path.splitext(os.path.basename(base_path))[0]
                parent_safe = self._sanitize_output_base(parent_base_name)
                metadata_common = dict(metadata)
                metadata_common.setdefault("rows", raw_rows)
                metadata_common.setdefault("cols", raw_cols)
                metadata_common.setdefault("tile_height", tile_height_px)
                metadata_common.setdefault("tile_width", tile_width_px)
                metadata_common.setdefault("original_height", processed_binary.shape[0])
                metadata_common.setdefault("original_width", processed_binary.shape[1])
                metadata_original = dict(metadata_common)
                metadata_original.update({"role": "original", "source_path": base_path})
                item["tile_metadata"] = metadata_original
                item["analysis_params"] = {
                    "fine": base_params.get("fine"),
                    "coarse": base_params.get("coarse"),
                }
                item["analysis_parent"] = None

                orig_path = item.get("path")
                if isinstance(orig_path, str) and orig_path:
                    base_root, base_ext = os.path.splitext(orig_path)
                else:
                    base_root, base_ext = os.path.splitext(base_path)

                next_iteration = existing_iteration_map.get(base_path, 0) + 1
                generated_items: List[Dict[str, object]] = []
                for arr, permutation in zip(rearranged_arrays, permutations):
                    if self.app.is_cancel_requested():
                        cancelled = True
                        break
                    iteration = next_iteration
                    next_iteration += 1
                    arr_uint8 = (arr > 0).astype(np.uint8)
                    raw_shuffled_tiles = [raw_tiles[i] for i in permutation]
                    raw_assembled = assemble_tiles(raw_shuffled_tiles, metadata_common.get("rows", raw_rows), metadata_common.get("cols", raw_cols))
                    raw_cropped = raw_assembled[:raw_shape[0], :raw_shape[1], ...]
                    raw_rearranged = raw_cropped.astype(source_original.dtype, copy=False).copy()
                    if base_ext:
                        rearranged_path = f"{base_root}_rearranged_{iteration:02d}{base_ext}"
                    else:
                        rearranged_path = f"{base_root}_rearranged_{iteration:02d}"
                    generated_item = self._create_batch_item(rearranged_path, raw_rearranged)
                    generated_item["processed"] = arr_uint8.copy()
                    generated_item["analysis_params"] = {
                        "fine": base_params.get("fine"),
                        "coarse": base_params.get("coarse"),
                    }
                    tile_meta = dict(metadata_common)
                    tile_meta.update({"role": "rearranged", "iteration": iteration, "source_path": base_path})
                    generated_item["tile_metadata"] = tile_meta
                    generated_item["generated_from"] = base_path
                    generated_item["analysis_parent"] = parent_safe
                    generated_items.append(generated_item)
                    advance_progress()
                if cancelled:
                    break
                existing_iteration_map[base_path] = next_iteration - 1
                total_generated += len(generated_items)
                new_batch.extend(generated_items)

                cols_meta = metadata_common.get("cols")
                rows_meta = metadata_common.get("rows")
                tile_w_meta = metadata_common.get("tile_width")
                tile_h_meta = metadata_common.get("tile_height")
                summary_messages.append(
                    f"{os.path.basename(base_path) or base_path}: {len(generated_items)} tiles "
                    f"({cols_meta}x{rows_meta}, {tile_w_meta}x{tile_h_meta} px)"
                )
        finally:
            self.app.hide_loading()

        if cancelled:
            self.app.log_message("Tiled image generation cancelled.")
            return

        self._set_batch_items(new_batch)
        if self._is_batch_mode:
            # Restore selection to whichever item was active before re-building the list, clamped to new bounds.
            if 0 <= original_current_index < len(self.batch_items):
                self._assign_current_entry(original_current_index)
        else:
            base_index = target_indices[0]
            if 0 <= base_index < len(self.batch_items):
                self._assign_current_entry(base_index)
        self._start_update_preview()
        self._set_variant_view_mode("tile")

        if total_generated:
            self.app.log_message(f"Prepared {total_generated} rearranged images across {len(target_indices)} base image(s)")
            for message in summary_messages:
                self.app.log_message(f" - {message}")
        else:
            self.app.log_message("No rearranged images were generated.")

    def _open_jitter_dialog(self) -> None:
        if not self.batch_items:
            self.app.log_message("Load an image before generating jittered images")
            return

        if self._is_batch_mode:
            target_indices = [
                idx
                for idx, item in enumerate(self.batch_items)
                if not self._is_generated_item(item)
            ]
        else:
            index = self.current_batch_index if 0 <= self.current_batch_index < len(self.batch_items) else 0
            base_index = self._resolve_base_index(index)
            if base_index is None:
                self.app.log_message("No suitable base image available for jitter generation")
                return
            target_indices = [base_index]

        if not target_indices:
            self.app.log_message("No suitable base images available for jitter generation")
            return

        stats_missing = [
            idx for idx in target_indices if not isinstance(self.batch_items[idx].get("stats"), dict)
        ]
        if stats_missing:
            self.app.log_message("Run 'Calculate statistics' first so objects can be identified for jittering.")
            return

        dialog = JitterDialog(self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        config = dialog.get_result()
        if not config:
            return
        distance_mode = config.get("distance_mode") or "constant"
        distance = int(config.get("distance", 0) or 0)
        min_distance = int(config.get("min_distance", 0) or 0)
        max_distance = int(config.get("max_distance", 0) or 0)
        distance_scope = config.get("distance_scope") or "per_result"
        copies = int(config.get("count", 0) or 0)
        if copies <= 0:
            self.app.log_message("Copy count must be a positive integer")
            return
        if distance_mode == "range":
            if min_distance <= 0 or max_distance <= 0:
                self.app.log_message("Distance bounds must be positive integers")
                return
            if min_distance > max_distance:
                self.app.log_message("Minimum distance cannot exceed maximum distance")
                return
            if distance_scope not in {"per_result", "per_object", "size_scaled"}:
                distance_scope = "per_result"
        else:
            if distance <= 0:
                self.app.log_message("Distance must be a positive integer")
                return
            distance_scope = "per_result"
        direction_mode = config.get("direction_mode") or "per_object"
        prevent_overlap = bool(config.get("prevent_overlap", False))
        seed = config.get("seed")
        rng = np.random.default_rng(seed)

        existing_iteration_map: Dict[str, int] = {}
        for entry in self.batch_items:
            metadata = entry.get("jitter_metadata")
            if not isinstance(metadata, dict):
                continue
            source = metadata.get("source_path")
            iteration = metadata.get("iteration")
            if not source or iteration is None:
                continue
            try:
                iteration_int = int(iteration)
            except (TypeError, ValueError):
                continue
            existing_iteration_map[source] = max(existing_iteration_map.get(source, 0), iteration_int)

        new_batch: List[Dict[str, object]] = []
        total_generated = 0
        summary_messages: List[str] = []
        original_current_index = self.current_batch_index
        total_expected = len(target_indices) * copies
        progress_value = 0
        progress_dialog: Optional[QtWidgets.QProgressDialog] = None

        def advance_progress(amount: int = 1) -> None:
            nonlocal progress_value
            if total_expected <= 0:
                return
            progress_value = min(progress_value + amount, total_expected)
            if progress_dialog:
                progress_dialog.setValue(progress_value)
            self.app.show_loading("Generating jittered images...", progress=(progress_value, total_expected))
            QtWidgets.QApplication.processEvents()

        if total_expected > 0:
            progress_dialog = QtWidgets.QProgressDialog("Generating jittered images...", "", 0, total_expected, self)
            progress_dialog.setWindowTitle("Generating jittered images")
            progress_dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
            progress_dialog.setCancelButton(None)
            progress_dialog.setAutoClose(True)
            progress_dialog.setMinimumDuration(0)
            progress_dialog.setValue(0)
            progress_dialog.show()
            self.app.show_loading("Generating jittered images...", progress=(0, total_expected))
        else:
            self.app.show_loading("Generating jittered images...")
        self.app.begin_operation()
        cancelled = False

        try:
            for idx, item in enumerate(self.batch_items):
                new_batch.append(item)
                if idx not in target_indices:
                    continue
                if self.app.is_cancel_requested():
                    cancelled = True
                    break

                base_path = item.get("path") or f"image_{idx:03d}"
                label_map = self._load_label_map_for_item(item)
                if label_map is None:
                    self.app.log_message(
                        f"Skipping {os.path.basename(base_path) or base_path}: no detected objects available for jitter."
                    )
                    if total_expected > 0:
                        advance_progress(copies)
                    continue

                base_meta = item.get("jitter_metadata")
                if not isinstance(base_meta, dict):
                    base_meta = {}
                base_meta.update({"role": "original", "source_path": base_path})
                item["jitter_metadata"] = base_meta

                base_params = self._ensure_analysis_params(idx)
                base_root, base_ext = os.path.splitext(base_path)
                if not base_ext:
                    base_ext = ".png"
                parent_base_name = os.path.splitext(os.path.basename(base_path))[0]
                parent_safe = self._sanitize_output_base(parent_base_name)

                generated_items: List[Dict[str, object]] = []
                next_iteration = existing_iteration_map.get(base_path, 0) + 1
                for _ in range(copies):
                    if self.app.is_cancel_requested():
                        cancelled = True
                        break
                    jitter_distance: Optional[int] = None
                    if distance_mode == "range" and distance_scope in {"per_object", "size_scaled"}:
                        jittered = self._generate_jittered_binary(
                            label_map,
                            None,
                            rng,
                            direction_mode,
                            min_distance=min_distance,
                            max_distance=max_distance,
                            distance_scope=distance_scope,
                            prevent_overlap=prevent_overlap,
                        )
                    else:
                        if distance_mode == "range":
                            jitter_distance = int(rng.integers(min_distance, max_distance + 1))
                        else:
                            jitter_distance = distance
                        jittered = self._generate_jittered_binary(
                            label_map,
                            jitter_distance,
                            rng,
                            direction_mode,
                            distance_scope="per_result",
                            prevent_overlap=prevent_overlap,
                        )
                    if jittered is None:
                        if distance_mode == "range" and distance_scope in {"per_object", "size_scaled"}:
                            scope_desc = "within"
                            if distance_scope == "size_scaled":
                                scope_desc = "proportional to object size within"
                            self.app.log_message(
                                f"Unable to jitter objects for {os.path.basename(base_path) or base_path} {scope_desc} {min_distance}-{max_distance}px."
                            )
                        else:
                            self.app.log_message(
                                f"Unable to jitter objects for {os.path.basename(base_path) or base_path} with distance {jitter_distance}px."
                            )
                        advance_progress()
                        break
                    arr_uint8 = (jittered > 0).astype(np.uint8)
                    display_uint8 = (arr_uint8 * 255).astype(np.uint8)
                    if self.invert_check.isChecked():
                        display_uint8 = invert_array(display_uint8)
                    raw_display = display_uint8.astype(np.float64)
                    target_path = f"{base_root}_jitter_{next_iteration:02d}{base_ext}"
                    generated_item = self._create_batch_item(target_path, raw_display)
                    generated_item["processed"] = arr_uint8.copy()
                    generated_item["analysis_params"] = {
                        "fine": base_params.get("fine"),
                        "coarse": base_params.get("coarse"),
                    }
                    generated_item["generated_from"] = base_path
                    generated_item["analysis_parent"] = parent_safe
                    generated_item["object_labels_path"] = None
                    generated_item["jitter_metadata"] = {
                        "role": "jittered",
                        "iteration": next_iteration,
                        "source_path": base_path,
                        "distance": jitter_distance,
                        "distance_mode": distance_mode,
                        "distance_scope": distance_scope,
                        "min_distance": min_distance if distance_mode == "range" else None,
                        "max_distance": max_distance if distance_mode == "range" else None,
                        "direction_mode": direction_mode,
                        "prevent_overlap": prevent_overlap,
                    }
                    generated_items.append(generated_item)
                    next_iteration += 1
                    advance_progress()
                if cancelled:
                    break
                if not generated_items:
                    continue
                existing_iteration_map[base_path] = next_iteration - 1
                total_generated += len(generated_items)
                new_batch.extend(generated_items)
                if distance_mode == "range":
                    if distance_scope == "per_object":
                        distance_desc = f"{min_distance}-{max_distance}px range (per object)"
                    elif distance_scope == "size_scaled":
                        distance_desc = f"{min_distance}-{max_distance}px range (size-proportional)"
                    else:
                        distance_desc = f"{min_distance}-{max_distance}px range"
                else:
                    distance_desc = f"{distance}px"
                summary_messages.append(
                    f"{os.path.basename(base_path) or base_path}: {len(generated_items)} jittered copy(ies) at {distance_desc}"
                )
        finally:
            if progress_dialog:
                progress_dialog.setValue(total_expected)
                progress_dialog.close()
            self.app.hide_loading()

        if cancelled:
            self.app.log_message("Jitter generation cancelled.")
            return

        if total_generated == 0:
            self.app.log_message("No jittered images were generated.")
            return

        preserved_state = self._snapshot_batch_analysis_state()
        self._set_batch_items(new_batch)
        self._restore_batch_analysis_state(preserved_state)
        if self._is_batch_mode:
            if 0 <= original_current_index < len(self.batch_items):
                self._assign_current_entry(original_current_index)
        else:
            base_index = target_indices[0]
            if 0 <= base_index < len(self.batch_items):
                self._assign_current_entry(base_index)
        self._start_update_preview()
        self._set_variant_view_mode("jitter")

        self.app.log_message(f"Prepared {total_generated} jittered images across {len(target_indices)} base image(s)")
        for message in summary_messages:
            self.app.log_message(f" - {message}")

    def _clear_generated_images_prompt(self) -> None:
        has_jitter = self._has_jitter_items()
        has_tile = self._has_tile_items()
        if not has_jitter and not has_tile:
            self.app.log_message("No generated images to clear.")
            return
        if has_jitter and has_tile:
            msg = QtWidgets.QMessageBox(self)
            msg.setWindowTitle("Clear generated images")
            msg.setText("Choose which generated image types to clear.")
            clear_both_btn = msg.addButton("Clear both", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
            clear_jitter_btn = msg.addButton("Clear jittered only", QtWidgets.QMessageBox.ButtonRole.ActionRole)
            clear_tile_btn = msg.addButton("Clear tiled only", QtWidgets.QMessageBox.ButtonRole.ActionRole)
            msg.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
            msg.exec()
            clicked = msg.clickedButton()
            if clicked == clear_both_btn:
                self._clear_generated_images(clear_jitter=True, clear_tile=True)
            elif clicked == clear_jitter_btn:
                self._clear_generated_images(clear_jitter=True, clear_tile=False)
            elif clicked == clear_tile_btn:
                self._clear_generated_images(clear_jitter=False, clear_tile=True)
            return
        self._clear_generated_images(clear_jitter=has_jitter, clear_tile=has_tile)

    def _clear_generated_images(self, *, clear_jitter: bool, clear_tile: bool) -> None:
        if not clear_jitter and not clear_tile:
            return
        previous_path = None
        if 0 <= self.current_batch_index < len(self.batch_items):
            current_item = self.batch_items[self.current_batch_index]
            path = current_item.get("path")
            if isinstance(path, str):
                previous_path = path
        original_count = len(self.batch_items)
        snapshot = self._snapshot_batch_analysis_state()
        filtered_items: List[Dict[str, object]] = []
        removed_jitter = 0
        removed_tile = 0
        for item in self.batch_items:
            if clear_jitter and self._is_jitter_item(item):
                removed_jitter += 1
                continue
            if clear_tile and self._is_tile_item(item):
                removed_tile += 1
                continue
            filtered_items.append(item)
        if len(filtered_items) == original_count:
            self.app.log_message("No generated images matched the selected clear option.")
            return
        self._set_batch_items(filtered_items)
        self._restore_batch_analysis_state(snapshot)
        if previous_path and self.batch_items:
            for idx, item in enumerate(self.batch_items):
                item_path = item.get("path")
                if isinstance(item_path, str) and item_path == previous_path:
                    self._assign_current_entry(idx)
                    break
        if self.batch_items:
            current = self.current_batch_index if self.current_batch_index >= 0 else 0
            self._rebuild_preview_tabs_for_index(current)
            self._update_preview_row()
        message_parts: List[str] = []
        if clear_jitter:
            message_parts.append(f"{removed_jitter} jittered")
        if clear_tile:
            message_parts.append(f"{removed_tile} tiled")
        self.app.log_message(f"Cleared {' and '.join(message_parts)} generated image(s).")

    def _start_update_preview(self) -> None:
        if self.original_image is None:
            return
        if self._preview_worker_running:
            self._pending_preview_update = True
            return
        if self.edge_check.isChecked():
            self.app.show_loading("Applying edge detection...")
        self.app.begin_operation()
        worker = Worker(self._prepare_preview)
        worker.signals.result.connect(self._on_preview_ready)
        worker.signals.error.connect(self._handle_preview_error)
        worker.signals.finished.connect(self._on_preview_finished)
        self._preview_worker_running = True
        self.app.thread_pool.start(worker)

    def _prepare_preview(self) -> Dict[str, object]:
        if not self.batch_items:
            raise RuntimeError("No image loaded")
        results = []
        resampling = getattr(Image, "Resampling", Image)
        cancelled = False
        for idx, entry in enumerate(self.batch_items):
            if self.app.is_cancel_requested():
                cancelled = True
                break
            original = entry.get("original")
            if original is None:
                continue
            processed, display = self._apply_processing_steps(original)
            temp_path = os.path.join(tempfile.gettempdir(), f"fracstack_preview_{idx}.png")
            thumb = Image.fromarray(display)
            if thumb.mode != "L":
                thumb = thumb.convert("L")
            max_side = max(thumb.size)
            if max_side > 512:
                scale = 512 / max_side
                new_size = (
                    max(1, int(thumb.size[0] * scale)),
                    max(1, int(thumb.size[1] * scale)),
                )
                thumb = thumb.resize(new_size, resampling.LANCZOS)
            thumb.save(temp_path)
            results.append({"index": idx, "processed": processed, "preview_path": temp_path})
        return {"batch": results, "cancelled": cancelled}

    def _on_preview_ready(self, payload: Dict[str, object]) -> None:
        if payload.get("cancelled"):
            self.app.log_message("Preview update cancelled by user")
        batch = payload.get("batch")
        if isinstance(batch, list):
            for entry in batch:
                idx = entry.get("index")
                if idx is None or idx < 0 or idx >= len(self.batch_items):
                    continue
                processed = entry.get("processed")
                preview_path = entry.get("preview_path")
                if isinstance(processed, np.ndarray):
                    self.batch_items[idx]["processed"] = processed
                    if idx == self.current_batch_index:
                        self.processed_image = processed
                if isinstance(preview_path, str):
                    self.batch_items[idx]["preview_path"] = preview_path
            self._update_preview_row()
            if 0 <= self.current_batch_index < len(self.batch_items):
                self._assign_current_entry(self.current_batch_index)
            return
        processed = payload.get("processed")
        if isinstance(processed, np.ndarray):
            self.processed_image = processed
        path = payload.get("path")
        if isinstance(path, str):
            label = self._jitter_preview_label if self._variant_view_mode == "jitter" else "Editor"
            self.preview_modes[label] = path
            self._apply_preview_mode(label)
            self._refresh_preview_tabs()

    def _handle_preview_error(self, tb: str) -> None:
        self.app.log_message(f"Error updating preview:\r\n{tb}")

    def _on_preview_finished(self) -> None:
        self._preview_worker_running = False
        self.app.hide_loading()
        if self._pending_preview_update:
            self._pending_preview_update = False
            QtCore.QTimer.singleShot(0, self._start_update_preview)

    def _apply_preview_mode(self, label: str) -> None:
        # Get the path for the requested mode
        path = self.preview_modes.get(label)
        is_jitter_view = label == self._jitter_preview_label and self._variant_view_mode == "jitter"
        is_tile_view = label == self._tile_preview_label and self._variant_view_mode == "tile"
        info_text = ""
        show_info = False

        entry: Optional[Dict[str, object]] = None
        if 0 <= self.current_batch_index < len(self.batch_items):
            entry = self.batch_items[self.current_batch_index]

        # Determine if we should display jitter metadata
        if entry and isinstance(entry, dict):
            jitter_meta = entry.get("jitter_metadata")
            is_jitter_entry = (
                label == self._jitter_preview_label
            ) and isinstance(jitter_meta, dict) and jitter_meta.get("role") == "jittered"
            if is_jitter_entry:
                distance = jitter_meta.get("distance")
                scope = jitter_meta.get("distance_scope")
                mode = jitter_meta.get("distance_mode")
                if mode == "range" and scope in {"per_object", "size_scaled"}:
                    min_distance = jitter_meta.get("min_distance")
                    max_distance = jitter_meta.get("max_distance")
                    try:
                        min_val = int(min_distance)
                        max_val = int(max_distance)
                    except (TypeError, ValueError):
                        min_val = max_val = 0
                    if min_val > 0 and max_val >= min_val:
                        if scope == "size_scaled":
                            info_text = f"Jitter distance: {min_val}-{max_val} px (size-proportional)"
                        else:
                            info_text = f"Jitter distance: {min_val}-{max_val} px (randomized per object)"
                        show_info = True
                try:
                    distance_val = float(distance)
                except (TypeError, ValueError):
                    distance_val = None
                if not show_info and distance_val is not None and math.isfinite(distance_val):
                    mode_text = "randomized" if mode == "range" else "fixed"
                    if distance_val.is_integer():
                        distance_fmt = f"{int(distance_val)}"
                    else:
                        distance_fmt = f"{distance_val:.2f}"
                    info_text = f"Jitter distance: {distance_fmt} px ({mode_text})"
                    show_info = True
                if show_info and jitter_meta.get("prevent_overlap"):
                    info_text = f"{info_text}, no overlap"
            tile_meta = entry.get("tile_metadata")
            is_tile_entry = (
                label == self._tile_preview_label
            ) and isinstance(tile_meta, dict) and tile_meta.get("role") == "rearranged"
            if is_tile_entry:
                rows = tile_meta.get("rows")
                cols = tile_meta.get("cols")
                tile_w = tile_meta.get("tile_width")
                tile_h = tile_meta.get("tile_height")
                if rows and cols and tile_w and tile_h:
                    info_text = f"Tiles: {cols}x{rows} @ {tile_w}x{tile_h}px"
                    show_info = True

        if (label == "Editor" or is_jitter_view or is_tile_view) and entry is not None:
            if label == "Editor":
                display_array = self._extract_processed_display(entry)
                temp_name = f"fracstack_fullres_{self.current_batch_index}.png"
            else:
                display_array = self._extract_jitter_display(entry)
                if is_jitter_view:
                    temp_name = f"fracstack_jitter_fullres_{self.current_batch_index}.png"
                else:
                    temp_name = f"fracstack_tile_fullres_{self.current_batch_index}.png"
            if display_array is not None:
                temp_path = os.path.join(tempfile.gettempdir(), temp_name)
                from PIL import Image

                img = Image.fromarray(display_array)
                img.save(temp_path)
                self.preview_view.set_image_path(temp_path)
                self.current_preview_mode = label
                self._set_preview_info_text(info_text if show_info else "")
                return
            elif is_jitter_view or is_tile_view:
                fallback = entry.get("preview_path")
                if fallback and os.path.exists(fallback):
                    self.preview_view.set_image_path(fallback)
                    self.current_preview_mode = label
                    self._set_preview_info_text(info_text if show_info else "")
                    return
            else:
                original_path = entry.get("path")
                if original_path and os.path.exists(original_path):
                    self.preview_view.set_image_path(original_path)
                    self.current_preview_mode = label
                    self._set_preview_info_text("")
                    return
        
        # For analysis figures (Result, Scaling Plot, Object Outlines, Object Size Histogram)
        if path and os.path.exists(path):
                self.preview_view.set_image_path(path)
                self.current_preview_mode = label
        else:
            # If no path exists, show a placeholder or the editor image
            if entry is not None:
                original_path = entry.get("path")
                if original_path and os.path.exists(original_path):
                    self.preview_view.set_image_path(original_path)
                    self.current_preview_mode = label
        self._set_preview_info_text(info_text if show_info else "")

    def _extract_processed_display(self, entry: Dict[str, object]) -> Optional[np.ndarray]:
        processed = entry.get("processed")
        if not isinstance(processed, np.ndarray):
            return None
        if processed.max() > 1:
            return (processed > 0).astype(np.uint8) * 255
        return (processed * 255).astype(np.uint8)

    def _extract_jitter_display(self, entry: Dict[str, object]) -> Optional[np.ndarray]:
        display = self._extract_processed_display(entry)
        if display is not None:
            return display
        original = entry.get("original")
        if isinstance(original, np.ndarray):
            array = np.clip(original, 0, 255).astype(np.uint8, copy=False)
            if self.invert_check.isChecked():
                array = invert_array(array)
            return array
        return None

    def _refresh_preview_tabs(self) -> None:
        if not hasattr(self, 'preview_tabs'):
            return
        self.preview_tabs.blockSignals(True)
        while self.preview_tabs.count() > 0:
            self.preview_tabs.removeTab(0)
        current_index = -1
        for idx, (label, _path) in enumerate(self.preview_modes.items()):
            self.preview_tabs.addTab(label)
            self.preview_tabs.setTabData(idx, label)
            if label == self.current_preview_mode:
                current_index = idx
        if current_index == -1 and self.preview_modes:
            current_index = 0
            self.current_preview_mode = next(iter(self.preview_modes.keys()))
        if current_index >= 0:
            self.preview_tabs.setCurrentIndex(current_index)
        self.preview_tabs.blockSignals(False)
        if self.current_preview_mode in self.preview_modes:
            self._apply_preview_mode(self.current_preview_mode)

    def _on_preview_tab_changed(self, index: int) -> None:
        if index < 0:
            return
        label = self.preview_tabs.tabData(index)
        if label is None:
            label = self.preview_tabs.tabText(index)
        if not label:
            return
        self.current_preview_mode = label
        self._apply_preview_mode(label)
        self._sync_preview_row_selection(label)

    def _rebuild_preview_tabs_for_index(self, index: int, include_analysis: bool = True) -> None:
        modes: "OrderedDict[str, Optional[str]]" = OrderedDict()
        entry: Optional[Dict[str, object]] = None
        if 0 <= index < len(self.batch_items):
            entry = self.batch_items[index]

        if self._variant_view_mode == "jitter":
            preview_path = entry.get("preview_path") if isinstance(entry, dict) else None
            modes[self._jitter_preview_label] = preview_path
            if self.jitter_histogram_path and os.path.exists(self.jitter_histogram_path):
                modes[self._jitter_hist_label] = self.jitter_histogram_path
        elif self._variant_view_mode == "tile":
            preview_path = entry.get("preview_path") if isinstance(entry, dict) else None
            modes[self._tile_preview_label] = preview_path
            if self.tile_histogram_path and os.path.exists(self.tile_histogram_path):
                modes[self._tile_hist_label] = self.tile_histogram_path
        else:
            editor_path = entry.get("preview_path") if isinstance(entry, dict) else None
            modes["Editor"] = editor_path

        if include_analysis:
            outputs = self.analysis_outputs.get(index, {})
            per_dir = entry.get("analysis_dir") if isinstance(entry, dict) else None
            base = entry.get("analysis_base") if isinstance(entry, dict) else None
            for label in ["Result", "Scaling Plot", "Object Outlines", "Object Size Histogram"]:
                path = outputs.get(label)
                if (not path or not os.path.exists(path)) and per_dir and base:
                    alt = self._find_alternative_output(per_dir, base, label)
                    if alt:
                        outputs[label] = alt
                        path = alt
                if path and os.path.exists(path):
                    modes[label] = path

        if not modes:
            modes["Editor"] = None

        self.preview_modes = modes
        self._refresh_preview_row_options()
        if self._variant_view_mode == "jitter":
            desired_mode = self.current_preview_mode if self.current_preview_mode in modes else self._jitter_preview_label
        else:
            desired_mode = self.current_preview_mode if include_analysis else "Editor"
        if desired_mode not in modes and modes:
            desired_mode = next(iter(modes))
        self._refresh_preview_tabs()
        if modes:
            self.select_preview_mode(desired_mode)

    def reset_result_previews(self) -> None:
        """Reset only analysis result previews, keeping statistics figures."""
        index = self.current_batch_index if self.current_batch_index >= 0 else 0
        outputs = self.analysis_outputs.get(index, {})
        
        # Only remove analysis-specific images, keep statistics images
        outputs.pop("Result", None)
        outputs.pop("Scaling Plot", None)
        # Keep: "Object Outlines" and "Object Size Histogram"
        
        # Rebuild with include_analysis=True so statistics figures are kept
        self._rebuild_preview_tabs_for_index(index, include_analysis=True)

    def register_preview_mode(self, label: str, path: Optional[str], auto_select: bool = False) -> None:
        if not path or not os.path.exists(path):
            return
        index = self.current_batch_index if self.current_batch_index >= 0 else 0
        outputs = self.analysis_outputs.setdefault(index, {})
        outputs[label] = path
        self._rebuild_preview_tabs_for_index(index)
        if auto_select:
            self.select_preview_mode(label)

    def select_preview_mode(self, label: str) -> None:
        if label not in self.preview_modes:
            return
        self.current_preview_mode = label
        if hasattr(self, "preview_tabs"):
            for index in range(self.preview_tabs.count()):
                tab_label = self.preview_tabs.tabData(index)
                if tab_label is None:
                    tab_label = self.preview_tabs.tabText(index)
                if tab_label == label:
                    if self.preview_tabs.currentIndex() != index:
                        self.preview_tabs.blockSignals(True)
                        self.preview_tabs.setCurrentIndex(index)
                        self.preview_tabs.blockSignals(False)
                    break
        self._apply_preview_mode(label)
        self._sync_preview_row_selection(label)

    def _sync_preview_row_selection(self, label: str) -> None:
        if hasattr(self, "preview_row_combo"):
            combo = self.preview_row_combo
            index = combo.findText(label)
            if index >= 0 and combo.currentIndex() != index:
                combo.blockSignals(True)
                combo.setCurrentIndex(index)
                combo.blockSignals(False)
                self._update_preview_row()
            elif index >= 0:
                self._update_preview_row()

    def _refresh_preview_row_options(self) -> None:
        if not hasattr(self, "preview_row_combo"):
            return
        labels = self._get_preview_row_labels()
        if not labels:
            labels = ["Editor"]
        current = self.preview_row_combo.currentText()
        fallback = self.current_preview_mode if self.current_preview_mode in labels else (labels[0] if labels else "Editor")
        target = current if current in labels else fallback
        combo = self.preview_row_combo
        combo.blockSignals(True)
        combo.clear()
        for label in labels:
            combo.addItem(label)
        idx = combo.findText(target)
        if idx < 0 and labels:
            idx = combo.findText(labels[0])
        if idx >= 0 and combo.currentIndex() != idx:
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _get_preview_row_labels(self) -> List[str]:
        if self.preview_modes:
            return list(self.preview_modes.keys())
        if self._variant_view_mode == "jitter":
            return [self._jitter_preview_label]
        return ["Editor"]

    def _init_variant_menu(self) -> None:
        self.variant_menu = QtWidgets.QMenu(self.variant_toggle)
        self.variant_menu.setStyleSheet("QMenu { font-size: 13px; }")
        self.variant_action_group = QtGui.QActionGroup(self.variant_menu)
        self.variant_action_group.setExclusive(True)

        self.variant_original_action = QtGui.QAction("Original Images", self, checkable=True)
        self.variant_original_action.setData("original")
        self.variant_original_action.setChecked(True)
        self.variant_original_action.triggered.connect(lambda checked: self._on_variant_action_triggered("original", checked))
        self.variant_action_group.addAction(self.variant_original_action)
        self.variant_menu.addAction(self.variant_original_action)

        self.variant_jitter_action = QtGui.QAction("Jittered Images", self, checkable=True)
        self.variant_jitter_action.setData("jitter")
        self.variant_jitter_action.triggered.connect(lambda checked: self._on_variant_action_triggered("jitter", checked))
        self.variant_action_group.addAction(self.variant_jitter_action)
        self.variant_menu.addAction(self.variant_jitter_action)

        self.variant_tile_action = QtGui.QAction("Tiled Images", self, checkable=True)
        self.variant_tile_action.setData("tile")
        self.variant_tile_action.setEnabled(False)
        self.variant_tile_action.setToolTip("View rearranged/tiled variants")
        self.variant_tile_action.triggered.connect(lambda checked: self._on_variant_action_triggered("tile", checked))
        self.variant_action_group.addAction(self.variant_tile_action)
        self.variant_menu.addAction(self.variant_tile_action)

        self.variant_toggle.setMenu(self.variant_menu)

    def _on_variant_action_triggered(self, mode: str, checked: bool) -> None:
        if not checked:
            return
        self._set_variant_view_mode(mode)

    def _create_variant_icon(self) -> QtGui.QIcon:
        pixmap = QtGui.QPixmap(24, 20)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        base_color = QtGui.QColor("#d0d0d0")
        overlay_color = QtGui.QColor("#9a9a9a")
        pen = QtGui.QPen(QtGui.QColor("#2a2a2a"))
        pen.setWidth(1)
        painter.setPen(pen)
        painter.setBrush(overlay_color)
        painter.drawRoundedRect(QtCore.QRectF(6, 2, 14, 10), 2, 2)
        painter.setBrush(base_color)
        painter.drawRoundedRect(QtCore.QRectF(3, 7, 14, 10), 2, 2)
        painter.end()
        return QtGui.QIcon(pixmap)

    def _step_preview_mode(self, step: int) -> bool:
        if not self.preview_modes:
            return False
        labels = list(self.preview_modes.keys())
        if not labels:
            return False
        current_label = self.current_preview_mode if self.current_preview_mode in labels else labels[0]
        current_index = labels.index(current_label)
        new_index = (current_index + step) % len(labels)
        target = labels[new_index]
        self.select_preview_mode(target)
        return True

    def _restore_preview_mode(self, label: Optional[str]) -> None:
        target = label if label and label in self.preview_modes else None
        if target is None and "Editor" in self.preview_modes:
            target = "Editor"
        if target:
            self.select_preview_mode(target)

    def _apply_processing_steps(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        current = image.copy()
        if self.threshold_enabled.isChecked():
            current = self._apply_threshold(current)
        if self.edge_check.isChecked():
            current = self._apply_edge_detection(current)
        if self.invert_check.isChecked():
            current = invert_array(current)
        processed = current.astype(np.uint8)
        if processed.max() > 1:
            binary = (processed > 0).astype(np.uint8)
            display = processed
        else:
            binary = processed.copy()
            display = (processed * 255).astype(np.uint8)
        return binary, display
    def _apply_threshold(self, image: np.ndarray) -> np.ndarray:
        strategy = "manual"
        for button, value in self._threshold_values.items():
            if button.isChecked():
                strategy = value
                break
        if strategy == "manual":
            value = self._sanitize_threshold_value()
        elif strategy == "auto":
            value = image.mean()
        return ((image >= value) * 255).astype(np.uint8)

    def _apply_edge_detection(self, image: np.ndarray) -> np.ndarray:
        if image.max() > 1:
            normalized = image.astype(np.float64) / 255.0
        else:
            normalized = image.astype(np.float64)
        edges = canny(normalized, sigma=1.0, low_threshold=0.1, high_threshold=0.2)
        return (edges.astype(np.uint8)) * 255

    def _start_calculate_stats(self) -> None:
        if not self.batch_items:
            self.app.log_message("No images loaded")
            self._update_stats_display(message="No images loaded")
            return
        indices = list(range(len(self.batch_items))) if self._is_batch_mode else [self.current_batch_index]
        indices = [idx for idx in indices if 0 <= idx < len(self.batch_items)]
        if not indices:
            self.app.log_message("No images available")
            self._update_stats_display(message="No images available")
            return
        self.app.show_loading("Calculating image statistics...")
        self.app.begin_operation()
        operation_id = self.app.get_current_operation_id()
        worker = Worker(self._calculate_stats_worker, indices, operation_id, progress_signal=True)
        worker.signals.progress.connect(self._on_stats_progress)
        worker.signals.result.connect(self._on_stats_ready)
        worker.signals.error.connect(lambda tb: self.app.log_message(f"Error calculating statistics:\r\n{tb}"))
        worker.signals.finished.connect(self.app.hide_loading)
        self.app.thread_pool.start(worker)

    def _calculate_stats_worker(self, indices: List[int], operation_id: int, progress_callback=None) -> Dict[str, object]:
        results: List[Dict[str, object]] = []
        log_messages: List[str] = []
        total = len(indices)
        cancelled = False
        for position, idx in enumerate(indices, 1):
            if self.app.is_cancel_requested():
                cancelled = True
                break
            if idx < 0 or idx >= len(self.batch_items):
                continue
            if self.app.is_cancel_requested():
                cancelled = True
                break
            entry = self.batch_items[idx]
            binary = entry.get("processed")
            if binary is None:
                original = entry.get("original")
                if original is None:
                    continue
                binary, _ = self._apply_processing_steps(original)
            else:
                binary = binary.copy()
            if binary.max() > 1:
                binary = (binary > 0).astype(np.uint8)
            height, width = binary.shape
            total_pixels = int(height * width)
            white = int(np.sum(binary > 0))
            black = total_pixels - white
            stats: Dict[str, object] = {
                "dimensions": f"{width} x {height}",
                "total_pixels": total_pixels,
                "white_pixels": white,
                "black_pixels": black,
            }
            fine_cutoff: Optional[int] = None
            coarse_cutoff: Optional[int] = None
            temp_dir: Optional[str] = None
            temp_name = f"processed_image_{idx}"
            local_logs = [f"Calculating image statistics for image {idx + 1}..."]
            
            # Emit progress update
            if progress_callback:
                progress_callback({"current": int(position), "total": int(total), "operation_id": operation_id})
            label_save_path: Optional[str] = None
            try:
                temp_dir = tempfile.mkdtemp(prefix="fracstack_stats_")
                local_logs.append("Analyzing objects and generating plots...")
                old_show = plt.show
                try:
                    plt.show = lambda *a, **k: None
                    largest_obj, smallest_obj, largest_diam, smallest_diam, min_feature_width, min_feature_obj, labeled = find_largest_smallest_objects(
                        binary, save_dir=temp_dir, f_name=temp_name, show=False
                    )
                    if largest_obj is not None and labeled is not None:
                        stats["num_objects"] = int(len(np.unique(labeled)) - 1)
                        stats["largest_object_area"] = int(getattr(largest_obj, "area", 0))
                        stats["largest_object_diameter"] = float(largest_diam) if largest_diam is not None else 0.0
                        stats["smallest_object_area"] = int(getattr(smallest_obj, "area", 0)) if smallest_obj else 0
                        stats["smallest_feature_width"] = float(min_feature_width) if min_feature_width is not None else 0.0
                        plot_object_outlines(labeled, largest_obj, min_feature_obj, f_name=temp_name, save_dir=temp_dir,
                                           largest_diameter=largest_diam, smallest_diameter=smallest_diam,
                                           min_feature_width=min_feature_width)
                        local_logs.append(f"Found {stats['num_objects']} objects")
                        fine_cutoff, coarse_cutoff = self._suggest_scale_cutoffs(stats, binary.shape)
                        label_save_path = self._persist_label_map(labeled, temp_dir, temp_name)
                    else:
                        stats["num_objects"] = 0
                        local_logs.append("No objects found in image")
                finally:
                    plt.show = old_show
                    plt.close("all")
            except Exception as exc:
                stats["object_analysis_error"] = str(exc)
                local_logs.append(f"Object analysis error: {exc}")
            log_messages.extend(local_logs)
            results.append({
                "index": idx,
                "stats": stats,
                "fine": fine_cutoff,
                "coarse": coarse_cutoff,
                "temp_dir": temp_dir,
                "temp_name": temp_name,
                "labels_path": label_save_path,
            })
        return {
            "batch": results,
            "log_messages": log_messages,
            "cancelled": cancelled,
            "operation_id": operation_id,
        }

    def _on_stats_progress(self, progress_data: Dict[str, object]) -> None:
        """Handle progress updates from statistics calculation."""
        if isinstance(progress_data, dict):
            # Ignore progress from cancelled/outdated operations
            operation_id = progress_data.get("operation_id", -1)
            if operation_id != self.app.get_current_operation_id():
                return
            
            current = int(progress_data.get("current", 0))
            total = int(progress_data.get("total", 1))
            self.app.show_loading("Calculating statistics", progress=(current, total))
    
    def _on_stats_ready(self, payload: Dict[str, object]) -> None:
        # Check if this result is from a cancelled/outdated operation
        operation_id = payload.get("operation_id", -1)
        if operation_id != self.app.get_current_operation_id():
            self.app.log_message(f"Ignoring results from cancelled operation")
            return
        
        if payload.get("cancelled"):
            self.app.log_message("Statistics calculation cancelled by user")
            return  # Don't process partial results when cancelled
        for message in payload.get("log_messages", []):
            self.app.log_message(str(message))
        updated_indices: List[int] = []
        batch = payload.get("batch")
        if isinstance(batch, list):
            for entry in batch:
                idx = entry.get("index")
                if idx is None:
                    continue
                stats = entry.get("stats")
                if isinstance(stats, dict):
                    self.stats_data[idx] = stats
                    if 0 <= idx < len(self.batch_items):
                        self.batch_items[idx]["stats"] = stats
                fine = entry.get("fine")
                coarse = entry.get("coarse")
                self._set_analysis_params(idx, fine, coarse)
                if idx == self.current_batch_index:
                    self._apply_analysis_params(idx)
                temp_dir = entry.get("temp_dir")
                temp_name = entry.get("temp_name")
                if isinstance(temp_dir, str) and temp_dir:
                    QtCore.QTimer.singleShot(0, lambda td=temp_dir, tn=str(temp_name), i=idx: self._load_stats_images(td, tn, i))
                updated_indices.append(idx)
                labels_path = entry.get("labels_path")
                if isinstance(labels_path, str) and 0 <= idx < len(self.batch_items):
                    self.batch_items[idx]["object_labels_path"] = labels_path
        else:
            stats = payload.get("stats")
            if isinstance(stats, dict):
                idx = self.current_batch_index if self.current_batch_index >= 0 else 0
                self.stats_data[idx] = stats
                if 0 <= idx < len(self.batch_items):
                    self.batch_items[idx]["stats"] = stats
                self._set_analysis_params(idx, payload.get("fine"), payload.get("coarse"))
                if idx == self.current_batch_index:
                    self._apply_analysis_params(idx)
                updated_indices.append(idx)
                labels_path = payload.get("labels_path")
                if isinstance(labels_path, str) and 0 <= idx < len(self.batch_items):
                    self.batch_items[idx]["object_labels_path"] = labels_path
        self._update_stats_selector_options()
        if self.current_batch_index in updated_indices:
            self._display_stats_for_index(self.current_batch_index)
        elif updated_indices:
            self._display_stats_for_index(updated_indices[0])

    def _reset_stats_display(self) -> None:
        for label in self.stats_labels.values():
            label.setText("-")
        self.stats_message.setText("")

    def _update_stats_display(self, stats: Optional[Dict[str, object]] = None, message: Optional[str] = None) -> None:
        if stats:
            for key, value in stats.items():
                if key not in self.stats_labels:
                    continue
                if isinstance(value, float) and not value.is_integer():
                    text = f"{value:.2f}"
                elif isinstance(value, (int, float)):
                    text = str(int(value))
                else:
                    text = str(value)
                self.stats_labels[key].setText(text)
        if message:
            self.stats_message.setText(message)
        elif stats and "object_analysis_error" in stats:
            self.stats_message.setText(f"Object analysis error: {stats['object_analysis_error']}")
        else:
            self.stats_message.setText("")

    def _suggest_scale_cutoffs(
        self, stats: Dict[str, object], image_shape: Optional[tuple[int, int]]
    ) -> tuple[Optional[int], Optional[int]]:
        fine = None
        coarse = None
        # Use smallest_feature_width (minimum bounding box dimension across all objects)
        min_width = stats.get("smallest_feature_width") if stats else None
        largest = stats.get("largest_object_diameter") if stats else None
        if isinstance(min_width, (int, float)) and min_width > 0:
            fine = max(8, int(round(min_width * 2)))

        min_dim = min(image_shape) if image_shape else 0
        if min_dim is not None:
            coarse = max(1, min_dim // 5)
        else:
            coarse = largest if largest is not None else 1024
        return fine, coarse

    def _load_stats_images(self, temp_dir: str, base_name: str, index: Optional[int] = None) -> None:
        if not temp_dir:
            return
        if index is None:
            index = self.current_batch_index if self.current_batch_index >= 0 else 0
        outputs = self.analysis_outputs.setdefault(index, {})
        outlines = os.path.join(temp_dir, f"{base_name}_object_outlines.png")
        hist = os.path.join(temp_dir, f"{base_name}_object_size_hist.png")
        if os.path.exists(outlines):
            outputs["Object Outlines"] = outlines
        if os.path.exists(hist):
            outputs["Object Size Histogram"] = hist
        if index == self.current_batch_index:
            self._rebuild_preview_tabs_for_index(index)
        self._update_preview_row()

    def _persist_label_map(self, labeled: Optional[np.ndarray], temp_dir: Optional[str], base_name: str) -> Optional[str]:
        if labeled is None or temp_dir is None or not base_name:
            return None
        if labeled.size == 0 or np.max(labeled) == 0:
            return None
        try:
            os.makedirs(temp_dir, exist_ok=True)
        except OSError:
            return None
        path = os.path.join(temp_dir, f"{base_name}_labels.npy")
        try:
            max_label = int(np.max(labeled))
            if max_label < np.iinfo(np.uint16).max:
                array_to_save = labeled.astype(np.uint16, copy=False)
            else:
                array_to_save = labeled.astype(np.uint32, copy=False)
            np.save(path, array_to_save)
            return path
        except Exception:
            return None

    def _load_label_map_for_item(self, entry: Dict[str, object]) -> Optional[np.ndarray]:
        path = entry.get("object_labels_path")
        label_map: Optional[np.ndarray] = None
        if isinstance(path, str) and path and os.path.exists(path):
            try:
                label_map = np.load(path)
            except Exception:
                label_map = None
        if label_map is None:
            label_map = self._recompute_label_map(entry)
            if label_map is not None and isinstance(path, str) and path:
                try:
                    max_label = int(np.max(label_map))
                    dtype = np.uint16 if max_label < np.iinfo(np.uint16).max else np.uint32
                    np.save(path, label_map.astype(dtype, copy=False))
                except Exception:
                    pass
        return label_map

    def _recompute_label_map(self, entry: Dict[str, object]) -> Optional[np.ndarray]:
        processed: Optional[np.ndarray] = entry.get("processed")
        if processed is None:
            original = entry.get("original")
            if original is None:
                return None
            processed, _ = self._apply_processing_steps(original)
        if processed is None:
            return None
        binary = processed.copy()
        if binary.max() > 1:
            binary = (binary > 0).astype(np.uint8)
        labeled, count = measure.label(binary, connectivity=1, return_num=True)
        if count == 0:
            return None
        return labeled

    @staticmethod
    def _bbox_fits(bbox: tuple[int, int, int, int], dx: int, dy: int, shape: tuple[int, int]) -> bool:
        min_row, min_col, max_row, max_col = bbox
        height, width = shape
        new_min_row = min_row + dy
        new_max_row = max_row + dy
        new_min_col = min_col + dx
        new_max_col = max_col + dx
        return (
            new_min_row >= 0
            and new_min_col >= 0
            and new_max_row <= height
            and new_max_col <= width
        )

    @staticmethod
    def _vector_from_distance(distance: int, rng: np.random.Generator) -> tuple[int, int]:
        if distance <= 0:
            return 0, 0
        for _ in range(64):
            angle = rng.uniform(0.0, 2.0 * math.pi)
            dx = int(round(distance * math.cos(angle)))
            dy = int(round(distance * math.sin(angle)))
            if dx != 0 or dy != 0:
                return dx, dy
        return distance, 0

    @staticmethod
    def _vector_from_distance_with_angle(distance: int, angle: float) -> tuple[int, int]:
        if distance <= 0:
            return 0, 0
        dx = int(round(distance * math.cos(angle)))
        dy = int(round(distance * math.sin(angle)))
        if dx == 0 and dy == 0:
            if abs(math.cos(angle)) >= abs(math.sin(angle)):
                dx = 1 if math.cos(angle) >= 0 else -1
            else:
                dy = 1 if math.sin(angle) >= 0 else -1
        return dx, dy

    def _sample_shared_shift(
        self,
        regions: Sequence[object],
        distance: int,
        rng: np.random.Generator,
        shape: tuple[int, int],
    ) -> Optional[tuple[int, int]]:
        for _ in range(64):
            dx, dy = self._vector_from_distance(distance, rng)
            if all(hasattr(region, "bbox") and self._bbox_fits(region.bbox, dx, dy, shape) for region in regions):
                return dy, dx
        return None

    def _sample_shift_for_region(
        self,
        region: object,
        distance: int,
        rng: np.random.Generator,
        shape: tuple[int, int],
    ) -> Optional[tuple[int, int]]:
        if not hasattr(region, "bbox"):
            return None
        for _ in range(64):
            dx, dy = self._vector_from_distance(distance, rng)
            if self._bbox_fits(region.bbox, dx, dy, shape):
                return dy, dx
        return None

    @staticmethod
    def _shift_has_overlap(
        coords: np.ndarray,
        shift: tuple[int, int],
        occupied: Optional[np.ndarray],
        shape: tuple[int, int],
    ) -> bool:
        if occupied is None:
            return False
        height, width = shape
        dy, dx = shift
        new_rows = coords[:, 0] + dy
        new_cols = coords[:, 1] + dx
        valid = (
            (new_rows >= 0)
            & (new_rows < height)
            & (new_cols >= 0)
            & (new_cols < width)
        )
        if not np.any(valid):
            return True
        return bool(np.any(occupied[new_rows[valid], new_cols[valid]]))

    def _sample_shared_shifts_for_regions(
        self,
        regions: Sequence[object],
        distances: Sequence[int],
        rng: np.random.Generator,
        shape: tuple[int, int],
        *,
        prevent_overlap: bool = False,
    ) -> Optional[List[tuple[int, int]]]:
        if len(regions) != len(distances):
            return None
        for _ in range(64):
            angle = rng.uniform(0.0, 2.0 * math.pi)
            shifts: List[tuple[int, int]] = []
            fits = True
            occupied = np.zeros(shape, dtype=bool) if prevent_overlap else None
            for region, distance in zip(regions, distances):
                if not hasattr(region, "bbox"):
                    fits = False
                    break
                dx, dy = self._vector_from_distance_with_angle(int(distance), angle)
                if not self._bbox_fits(region.bbox, dx, dy, shape):
                    fits = False
                    break
                if occupied is not None:
                    coords = region.coords
                    new_rows = coords[:, 0] + dy
                    new_cols = coords[:, 1] + dx
                    if np.any(occupied[new_rows, new_cols]):
                        fits = False
                        break
                    occupied[new_rows, new_cols] = True
                shifts.append((dy, dx))
            if fits:
                return shifts
        return None

    @staticmethod
    def _compute_size_scaled_distances(
        regions: Sequence[object],
        min_distance: int,
        max_distance: int,
    ) -> List[int]:
        if not regions:
            return []
        span = max_distance - min_distance
        if span <= 0:
            return [int(min_distance)] * len(regions)
        areas: List[float] = []
        for region in regions:
            area_value = getattr(region, "area", 0.0)
            try:
                areas.append(float(area_value))
            except (TypeError, ValueError):
                areas.append(0.0)
        min_area = min(areas)
        max_area = max(areas)
        if max_area <= min_area:
            mid = int(round((min_distance + max_distance) / 2.0))
            return [mid] * len(regions)
        distances: List[int] = []
        for area in areas:
            normalized = (area - min_area) / (max_area - min_area)
            distance = int(round(min_distance + normalized * span))
            distances.append(max(min_distance, min(max_distance, distance)))
        return distances

    def _generate_jittered_binary(
        self,
        label_map: np.ndarray,
        distance: Optional[int],
        rng: np.random.Generator,
        direction_mode: str,
        *,
        min_distance: Optional[int] = None,
        max_distance: Optional[int] = None,
        distance_scope: str = "per_result",
        prevent_overlap: bool = False,
    ) -> Optional[np.ndarray]:
        if distance_scope in {"per_object", "size_scaled"}:
            if min_distance is None or max_distance is None or min_distance <= 0 or max_distance < min_distance:
                return None
        else:
            if distance is None or distance <= 0:
                return None
        regions = measure.regionprops(label_map)
        if not regions:
            return None
        height, width = label_map.shape
        result = np.zeros_like(label_map, dtype=np.uint8)
        shared_shift: Optional[tuple[int, int]] = None
        per_region_shifts: Optional[List[tuple[int, int]]] = None
        per_region_distances: Optional[List[int]] = None
        if distance_scope in {"per_object", "size_scaled"}:
            if distance_scope == "size_scaled":
                per_region_distances = self._compute_size_scaled_distances(
                    regions,
                    int(min_distance),  # type: ignore[arg-type]
                    int(max_distance),  # type: ignore[arg-type]
                )
            else:
                per_region_distances = [int(rng.integers(min_distance, max_distance + 1)) for _ in regions]  # type: ignore[arg-type]
            if direction_mode == "per_result":
                per_region_shifts = self._sample_shared_shifts_for_regions(
                    regions,
                    per_region_distances,
                    rng,
                    (height, width),
                    prevent_overlap=prevent_overlap,
                )
        elif direction_mode == "per_result":
            shared_shift = self._sample_shared_shift(regions, int(distance), rng, (height, width))

        # Process larger objects first when avoiding overlap to reduce placement failures.
        indexed_regions = list(enumerate(regions))
        if prevent_overlap:
            indexed_regions.sort(
                key=lambda pair: getattr(pair[1], "area", 0),
                reverse=True,
            )

        occupied = np.zeros((height, width), dtype=bool) if prevent_overlap else None

        for idx, region in indexed_regions:
            shift = shared_shift
            region_distance = int(distance) if distance is not None else 0
            if distance_scope in {"per_object", "size_scaled"}:
                if per_region_shifts is not None:
                    shift = per_region_shifts[idx]
                    region_distance = int(per_region_distances[idx]) if per_region_distances else 0
                else:
                    object_distance = int(per_region_distances[idx]) if per_region_distances else 0
                    region_distance = object_distance
                    if prevent_overlap:
                        shift = None
                        for _ in range(128):
                            candidate = self._sample_shift_for_region(
                                region,
                                object_distance,
                                rng,
                                (height, width),
                            )
                            if candidate is None:
                                continue
                            coords = region.coords
                            if self._shift_has_overlap(coords, candidate, occupied, (height, width)):
                                continue
                            shift = candidate
                            break
                    else:
                        shift = self._sample_shift_for_region(
                            region,
                            object_distance,
                            rng,
                            (height, width),
                        )
            elif shift is None:
                if prevent_overlap:
                    shift = None
                    for _ in range(128):
                        candidate = self._sample_shift_for_region(region, int(distance), rng, (height, width))
                        if candidate is None:
                            continue
                        coords = region.coords
                        if self._shift_has_overlap(coords, candidate, occupied, (height, width)):
                            continue
                        shift = candidate
                        break
                else:
                    shift = self._sample_shift_for_region(region, int(distance), rng, (height, width))
            if prevent_overlap and shift is not None:
                coords = region.coords
                if self._shift_has_overlap(coords, shift, occupied, (height, width)):
                    shift = None
                if shift is None:
                    for _ in range(192):
                        candidate = self._sample_shift_for_region(region, region_distance, rng, (height, width))
                        if candidate is None:
                            continue
                        if self._shift_has_overlap(coords, candidate, occupied, (height, width)):
                            continue
                        shift = candidate
                        break
            if shift is None:
                coords = region.coords
                if occupied is not None and np.any(occupied[coords[:, 0], coords[:, 1]]):
                    continue
                result[coords[:, 0], coords[:, 1]] = 1
                if occupied is not None:
                    occupied[coords[:, 0], coords[:, 1]] = True
                continue
            dy, dx = shift
            coords = region.coords
            new_rows = coords[:, 0] + dy
            new_cols = coords[:, 1] + dx
            valid = (
                (new_rows >= 0)
                & (new_rows < height)
                & (new_cols >= 0)
                & (new_cols < width)
            )
            if not np.any(valid):
                result[coords[:, 0], coords[:, 1]] = 1
                if occupied is not None:
                    occupied[coords[:, 0], coords[:, 1]] = True
                continue
            if occupied is not None:
                if np.any(occupied[new_rows[valid], new_cols[valid]]):
                    result[coords[:, 0], coords[:, 1]] = 1
                    occupied[coords[:, 0], coords[:, 1]] = True
                    continue
                occupied[new_rows[valid], new_cols[valid]] = True
            result[new_rows[valid], new_cols[valid]] = 1
        return result

    def register_analysis_outputs(self, per_dir: str, base: str, index: Optional[int] = None) -> None:
        if not per_dir or not base:
            return
        if index is None:
            index = self.current_batch_index if self.current_batch_index >= 0 else 0
        safe_base = self._sanitize_output_base(base)
        label_map = {
            "Result": f"{safe_base}_result.png",
            "Scaling Plot": f"{safe_base}_scaling_plot.png",
            "Object Outlines": f"{safe_base}_object_outlines.png",
            "Object Size Histogram": f"{safe_base}_object_size_hist.png",
        }
        outputs = self.analysis_outputs.setdefault(index, {})
        for label, filename in label_map.items():
            path = os.path.join(per_dir, filename)
            if os.path.exists(path):
                outputs[label] = path
            else:
                alt = self._find_alternative_output(per_dir, safe_base, label)
                if alt:
                    outputs[label] = alt
        if 0 <= index < len(self.batch_items):
            self.batch_items[index]["analysis_dir"] = per_dir
            self.batch_items[index]["analysis_base"] = safe_base
        self._rebuild_preview_tabs_for_index(index)
        self._update_preview_row()

    @staticmethod
    def _sanitize_output_base(name: str) -> str:
        safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace("[", "").replace("]", "")
        safe = safe.replace("{", "").replace("}", "").replace(",", "_")
        safe = "".join(ch for ch in safe if ch.isalnum() or ch in {"_", "-"})
        safe = safe.strip("_")
        return safe or "analysis"

    def _find_alternative_output(self, per_dir: str, base: str, label: str) -> Optional[str]:
        if not os.path.isdir(per_dir):
            return None
        keyword_map = {
            "Result": "result",
            "Scaling Plot": "scaling",
            "Object Outlines": "object_outlines",
            "Object Size Histogram": "object_size_hist",
        }
        keyword = keyword_map.get(label, label.lower())
        base_lower = base.lower() if base else ""
        matches: list[tuple[int, float, str]] = []
        for name in os.listdir(per_dir):
            lower = name.lower()
            if not lower.endswith('.png'):
                continue
            score = 0
            if base_lower and base_lower in lower:
                score = 1
            if keyword and keyword in lower:
                score = max(score, 2)
            if score == 0:
                continue
            path = os.path.join(per_dir, name)
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0.0
            matches.append((score, mtime, path))
        if not matches:
            return None
        matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return matches[0][2]

    def _prepare_analysis_item(self, idx: int, entry: Dict[str, object]) -> Optional[Dict[str, object]]:
        path = entry.get("path")
        processed = entry.get("processed")
        binary: Optional[np.ndarray]
        if isinstance(processed, np.ndarray):
            binary = processed.copy()
            if binary.max() > 1:
                binary = (binary > 0).astype(np.uint8)
        else:
            binary = None
        if self.app.is_unified_analysis_enabled():
            unified = self.app.get_unified_analysis_params()
            fine_value = unified.get("fine")
            coarse_value = unified.get("coarse")
        else:
            params = self._ensure_analysis_params(idx)
            fine_value = params.get("fine")
            coarse_value = params.get("coarse")
        target = "original"
        if self._is_jitter_item(entry):
            target = "jitter"
        elif self._is_tile_item(entry):
            target = "tile"
        item: Dict[str, object] = {
            "index": idx,
            "path": path,
            "processed": binary,
            "fine_cutoff": fine_value,
            "coarse_cutoff": coarse_value,
            "analysis_parent": entry.get("analysis_parent"),
            "analysis_target": target,
        }
        jitter_meta = entry.get("jitter_metadata")
        if isinstance(jitter_meta, dict):
            item["jitter_distance"] = jitter_meta.get("distance")
            item["distance_mode"] = jitter_meta.get("distance_mode")
        return item

    def get_processed_image_array(self) -> Optional[np.ndarray]:
        if self.processed_image is None:
            return None
        arr = self.processed_image.copy()
        if arr.max() > 1:
            arr = (arr > 0).astype(np.uint8)
        return arr.astype(np.uint8)

    def get_analysis_items(self) -> List[Dict[str, object]]:
        items: List[Dict[str, object]] = []
        for idx, entry in enumerate(self.batch_items):
            prepared = self._prepare_analysis_item(idx, entry)
            if prepared:
                items.append(prepared)
        return items

    def get_jitter_analysis_items(self) -> List[Dict[str, object]]:
        return [dict(item) for item in self.get_analysis_items() if item.get("analysis_target") == "jitter"]

    def get_original_analysis_items(self) -> List[Dict[str, object]]:
        return [dict(item) for item in self.get_analysis_items() if item.get("analysis_target") == "original"]

    def get_tile_analysis_items(self) -> List[Dict[str, object]]:
        return [dict(item) for item in self.get_analysis_items() if item.get("analysis_target") == "tile"]

    def is_batch_mode(self) -> bool:
        return self._is_batch_mode

    def get_analysis_outputs_for_index(self, index: int) -> Dict[str, str]:
        return self.analysis_outputs.get(index, {})

class FracStackWindow(QtWidgets.QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FracStack")
        # Adaptive window sizing based on screen dimensions
        screen = QtWidgets.QApplication.primaryScreen()
        if screen:
            screen_size = screen.availableGeometry()
            # Use 80% of screen width and height, with reasonable min/max bounds
            width = min(max(900, int(screen_size.width() * 0.8)), 1400)
            height = min(max(600, int(screen_size.height() * 0.8)), 1000)
            self.resize(width, height)
        else:
            self.resize(1200, 800)
        self._apply_dark_theme()
        self.thread_pool = QtCore.QThreadPool(self)
        self.path_edit: Optional[QtWidgets.QLineEdit] = None
        self.loading_label: Optional[QtWidgets.QLabel] = None
        self.loading_progress_bar: Optional[QtWidgets.QProgressBar] = None
        self.cancel_button: Optional[QtWidgets.QPushButton] = None
        self._current_workers: List[Worker] = []  # Track active workers for cancellation
        self._cancel_requested = False
        self._operation_id = 0  # Track operation IDs to ignore cancelled operations
        self._current_operation_id = 0
        self._loading_timer = QtCore.QTimer(self)
        self._loading_timer.timeout.connect(self._animate_loading)
        self._loading_base_message = "Processing..."
        self._loading_spin_state = 0
        self._loading_progress: Optional[Tuple[int, int]] = None
        self._last_context: Dict[str, object] = {
            "base": None,
            "image_path": None,
            "per_dir": None,
            "batch": None,
            "parent_dir": None,
        }
        self._jitter_highlight_config: Dict[str, object] = {
            "mode": "none",
            "value": 5,
            "metric": "r2",
            "d_range_enabled": False,
            "d_min": 0.0,
            "d_max": 3.0,
        }
        self._tile_highlight_config: Dict[str, object] = dict(self._jitter_highlight_config)
        self._last_save_directory: Optional[str] = None
        self._save_figure_preferences: Dict[str, bool] = {
            "Result": True,
            "Scaling Plot": True,
            "Object Outlines": False,
            "Object Size Histogram": False,
            "Jitter Histograms": False,
        }
        self._use_unified_analysis = False
        self._analysis_mode = "per_image"
        self._unified_analysis_params: Dict[str, Optional[int]] = {"fine": None, "coarse": None}
        self._pending_jitter_operations: Set[int] = set()
        self._pending_tile_operations: Set[int] = set()
        self._per_image_params_snapshot: Optional[Dict[int, Dict[str, Optional[int]]]] = None
        self.global_min_input: Optional[QtWidgets.QLineEdit] = None
        self.global_max_input: Optional[QtWidgets.QLineEdit] = None
        self.global_params_toggle: Optional[QtWidgets.QCheckBox] = None
        self.global_params_section: Optional[CollapsibleSection] = None
        self.dynamic_params_section: Optional[CollapsibleSection] = None
        self.dynamic_min_input: Optional[QtWidgets.QLineEdit] = None
        self.dynamic_max_input: Optional[QtWidgets.QLineEdit] = None
        self.dynamic_nsizes_input: Optional[QtWidgets.QLineEdit] = None
        self.dynamic_noff_input: Optional[QtWidgets.QLineEdit] = None
        self.dynamic_min_r2_input: Optional[QtWidgets.QLineEdit] = None
        
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(8)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, self)
        main_layout.addWidget(splitter, 1)
        self.image_editor = ImageEditorWidget(splitter, self)
        self.image_editor.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        splitter.addWidget(self.image_editor)
        self.analysis_panel = self._build_analysis_panel(splitter)
        splitter.addWidget(self.analysis_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)

    def _apply_dark_theme(self) -> None:
        """Apply a dark theme with black, grey, and white colors only."""
        dark_stylesheet = """
            QMainWindow {
                background-color: #0a0a0a;
                border: none;
            }
            QWidget {
                background-color: #0a0a0a;
                color: #d0d0d0;
                border: none;
            }
            QLabel {
                color: #d0d0d0;
                background: #0a0a0a;
                border: 1px solid #0a0a0a;
                padding: 0px;
                margin: 0px;
            }
            QPushButton {
                background-color: #2a2a2a;
                color: #d0d0d0;
                border: 1px solid #4a4a4a;
                padding: 5px;
                border-radius: 3px;
            }
            QPushButton:hover {
                background-color: #3a3a3a;
                border: 1px solid #5a5a5a;
            }
            QPushButton:pressed {
                background-color: #1a1a1a;
            }
            QPushButton:disabled {
                background-color: #1a1a1a;
                color: #555555;
            }
            QLineEdit {
                background-color: #1a1a1a;
                color: #d0d0d0;
                border: 1px solid #4a4a4a;
                padding: 3px;
                border-radius: 2px;
            }
            QLineEdit:focus {
                border: 1px solid #707070;
            }
            QTextEdit {
                background-color: #1a1a1a;
                color: #d0d0d0;
                border: 1px solid #4a4a4a;
            }
            QComboBox {
                background-color: #1a1a1a;
                color: #d0d0d0;
                border: 1px solid #4a4a4a;
                padding: 3px;
                border-radius: 2px;
            }
            QComboBox:hover {
                border: 1px solid #5a5a5a;
            }
            QComboBox::drop-down {
                border: none;
                padding-right: 5px;
            }
            QComboBox QAbstractItemView {
                background-color: #1a1a1a;
                color: #d0d0d0;
                selection-background-color: #3a3a3a;
                selection-color: #ffffff;
                border: 1px solid #4a4a4a;
            }
            QCheckBox {
                color: #d0d0d0;
                background: #0a0a0a;
                border: 1px solid #0a0a0a;
                padding: 0px;
                margin: 0px;
            }
            QCheckBox::indicator {
                border: 1px solid #4a4a4a;
                background: #1a1a1a;
                width: 13px;
                height: 13px;
            }
            QCheckBox::indicator:checked {
                background: #ffffff;
                border: 1px solid #ffffff;
            }
            QRadioButton {
                color: #d0d0d0;
                background: #0a0a0a;
                border: 1px solid #0a0a0a;
                padding: 0px;
                margin: 0px;
            }
            QRadioButton::indicator {
                border: 1px solid #4a4a4a;
                background: #1a1a1a;
                width: 13px;
                height: 13px;
            }
            QRadioButton::indicator:checked {
                background: #ffffff;
                border: 1px solid #ffffff;
            }
            QGroupBox {
                color: #d0d0d0;
                background-color: transparent;
                border: 1px solid #4a4a4a;
                border-radius: 5px;
                margin-top: 2px;
                padding-top: 8px;
                font-weight: normal;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 2px 5px;
                color: #d0d0d0;
                background: #0a0a0a;
                border: 1px solid #0a0a0a;
            }
            QFrame {
                background-color: transparent;
                border: none;
            }
            QScrollArea {
                background-color: #0a0a0a;
                border: none;
            }
            QScrollBar:vertical {
                background-color: #1a1a1a;
                width: 12px;
                margin: 0;
                border: none;
            }
            QScrollBar::handle:vertical {
                background-color: #4a4a4a;
                min-height: 20px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #5a5a5a;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar:horizontal {
                background-color: #1a1a1a;
                height: 12px;
                margin: 0;
                border: none;
            }
            QScrollBar::handle:horizontal {
                background-color: #4a4a4a;
                min-width: 20px;
                border-radius: 6px;
            }
            QScrollBar::handle:horizontal:hover {
                background-color: #5a5a5a;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
            QTabBar {
                border: none;
                background: transparent;
            }
            QTabBar::tab {
                background-color: #1a1a1a;
                color: #d0d0d0;
                border: 1px solid #4a4a4a;
                padding: 5px 10px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #3a3a3a;
                border-bottom: 2px solid #ffffff;
            }
            QTabBar::tab:hover {
                background-color: #2a2a2a;
            }
            QProgressBar {
                border: none;
                text-align: center;
                background-color: #1a1a1a;
                height: 30px;
                border-radius: 10px;
                color: #d0d0d0;
            }
            QProgressBar::chunk {
                background-color: #ffffff;
                border-radius: 10px;
                margin: 0px;
                border: none;
            }
            QSplitter::handle {
                background-color: #0a0a0a;
                border: none;
            }
            QToolButton {
                border: 1px solid #0a0a0a;
                background: #0a0a0a;
                color: #d0d0d0;
                padding: 2px;
            }
            QFormLayout {
                border: 1px solid #0a0a0a;
                background: #0a0a0a;
            }
            QVBoxLayout {
                border: 1px solid #0a0a0a;
            }
            QHBoxLayout {
                border: 1px solid #0a0a0a;
            }
        """
        self.setStyleSheet(dark_stylesheet)

    def register_path_field(self, field: QtWidgets.QLineEdit) -> None:
        self.path_edit = field
        field.returnPressed.connect(self.load_image_to_editor)

    def register_loading_label(self, label: QtWidgets.QLabel) -> None:
        self.loading_label = label

    def register_loading_progress_bar(self, bar: QtWidgets.QProgressBar) -> None:
        self.loading_progress_bar = bar

    def register_cancel_button(self, button: QtWidgets.QPushButton) -> None:
        self.cancel_button = button

    def clear_per_image_params_snapshot(self) -> None:
        self._per_image_params_snapshot = None

    def _play_completion_sound(self) -> None:
        """Play a completion sound using system beep (cross-platform)."""
        try:
            if sys.platform == 'win32':
                # Windows: Use winsound for a pleasant beep
                import winsound
                # Play two ascending beeps
                winsound.Beep(440, 150)  # A4 for 150ms
                winsound.Beep(554, 150)  # C#5 for 150ms
            elif sys.platform == 'darwin':
                # macOS: Use system beep (can also use afplay for custom sounds)
                os.system('afplay /System/Library/Sounds/Glass.aiff')
            else:
                # Linux/Other: Use system bell
                print('\a')  # Terminal bell
        except Exception as e:
            # Fallback to simple terminal bell if anything fails
            try:
                print('\a')
            except:
                pass  # Silently fail if even terminal bell doesn't work

    def begin_operation(self) -> None:
        self._cancel_requested = False
        self._operation_id += 1
        self._current_operation_id = self._operation_id

    def is_cancel_requested(self) -> bool:
        return self._cancel_requested
    
    def get_current_operation_id(self) -> int:
        """Get the current operation ID for tracking."""
        return self._current_operation_id

    def cancel_current_operation(self) -> None:
        """Cancel all currently running operations."""
        self._cancel_requested = True
        # Clear the thread pool to stop new tasks from starting
        self.thread_pool.clear()
        
        # Hide loading and cancel button
        self.hide_loading()
        
        # Log the cancellation
        self.log_message("Operation cancelled by user")
        
        # Clear the worker list
        self._current_workers.clear()

    def _build_analysis_panel(self, parent: QtWidgets.QWidget) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget(parent)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll, 1)
        content = QtWidgets.QWidget()
        scroll.setWidget(content)
        form_layout = QtWidgets.QVBoxLayout(content)
        form_layout.setSpacing(10)
        title = QtWidgets.QLabel('Fractal Analysis')
        title_font = title.font()
        title_font.setPointSize(title_font.pointSize() + 4)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setStyleSheet("QLabel { border: none; background: transparent; }")
        form_layout.addWidget(title)
        # Add spacing before Mode title
        spacer = QtWidgets.QWidget()
        spacer.setFixedHeight(8)
        form_layout.addWidget(spacer)
        mode_label = QtWidgets.QLabel('Mode')
        mode_font = mode_label.font()
        mode_font.setPointSize(mode_font.pointSize() + 1)
        mode_font.setBold(True)
        mode_label.setFont(mode_font)
        mode_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        form_layout.addWidget(mode_label)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(['D0', 'D1'])
        form_layout.addWidget(self.mode_combo)
        # Add spacing before Parameters title
        spacer = QtWidgets.QWidget()
        spacer.setFixedHeight(16)
        form_layout.addWidget(spacer)
        params_label = QtWidgets.QLabel('Parameters')
        params_label.setFont(title_font)
        params_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        form_layout.addWidget(params_label)

        # Per-image parameters section with checkbox
        per_image_section = CollapsibleSection('Per Image Parameters', expanded=True, with_checkbox=True)
        self.per_image_checkbox = per_image_section._checkbox
        self.per_image_checkbox.setChecked(True)
        self.per_image_checkbox.toggled.connect(self._on_per_image_params_toggled)
        
        per_image_layout = QtWidgets.QVBoxLayout()
        per_image_layout.setContentsMargins(0, 0, 0, 0)
        per_image_layout.setSpacing(6)
        self.min_input = self._add_param_field(per_image_layout, 'Fine scale cutoff', '16')
        self.max_input = self._add_param_field(per_image_layout, 'Coarse scale cutoff', '506')
        self.nsizes_input = self._add_param_field(per_image_layout, 'Number of sizes', '100')
        self.noff_input = self._add_param_field(per_image_layout, 'Number of offsets', '100')
        self.min_input.editingFinished.connect(self._on_analysis_parameter_changed)
        self.max_input.editingFinished.connect(self._on_analysis_parameter_changed)
        per_image_section.setContentLayout(per_image_layout)
        form_layout.addWidget(per_image_section)

        # Global parameters section with checkbox
        self.global_params_section = CollapsibleSection('Global Parameters', expanded=False, with_checkbox=True)
        self.global_params_checkbox = self.global_params_section._checkbox
        self.global_params_checkbox.setChecked(False)
        self.global_params_checkbox.toggled.connect(self._on_global_params_toggled)
        
        global_params_layout = QtWidgets.QVBoxLayout()
        global_params_layout.setContentsMargins(0, 0, 0, 0)
        global_params_layout.setSpacing(6)
        self.global_min_input = self._add_param_field(global_params_layout, 'Fine scale cutoff', '16')
        self.global_max_input = self._add_param_field(global_params_layout, 'Coarse scale cutoff', '506')
        self.global_nsizes_input = self._add_param_field(global_params_layout, 'Number of sizes', '100')
        self.global_noff_input = self._add_param_field(global_params_layout, 'Number of offsets', '100')
        self.global_min_input.editingFinished.connect(self._on_global_parameter_changed)
        self.global_max_input.editingFinished.connect(self._on_global_parameter_changed)
        self.global_params_section.setContentLayout(global_params_layout)
        form_layout.addWidget(self.global_params_section)

        # Dynamic parameters section with checkbox
        self.dynamic_params_section = CollapsibleSection('Dynamic Parameters', expanded=False, with_checkbox=True)
        self.dynamic_params_checkbox = self.dynamic_params_section._checkbox
        self.dynamic_params_checkbox.setChecked(False)
        self.dynamic_params_checkbox.toggled.connect(self._on_dynamic_params_toggled)

        dynamic_params_layout = QtWidgets.QVBoxLayout()
        dynamic_params_layout.setContentsMargins(0, 0, 0, 0)
        dynamic_params_layout.setSpacing(6)
        self.dynamic_min_input = self._add_param_field(dynamic_params_layout, 'Fine scale cutoff', '16')
        self.dynamic_max_input = self._add_param_field(dynamic_params_layout, 'Coarse scale cutoff', '506')
        self.dynamic_nsizes_input = self._add_param_field(dynamic_params_layout, 'Number of sizes', '100')
        self.dynamic_noff_input = self._add_param_field(dynamic_params_layout, 'Number of offsets', '100')
        self.dynamic_min_r2_input = self._add_param_field(dynamic_params_layout, 'Min R^2 (stretch)', '0.9985')
        self.dynamic_min_r2_input.setToolTip('Minimum R^2 threshold used when stretching the dynamic box-counting range.')
        self.dynamic_params_section.setContentLayout(dynamic_params_layout)
        form_layout.addWidget(self.dynamic_params_section)

        # Add spacing before Run analysis button
        spacer = QtWidgets.QWidget()
        spacer.setFixedHeight(12)
        form_layout.addWidget(spacer)
        run_btn = QtWidgets.QPushButton('Run analysis')
        run_btn.clicked.connect(self.run_analysis)
        form_layout.addWidget(run_btn)
        # Add spacing before Save results button
        spacer = QtWidgets.QWidget()
        spacer.setFixedHeight(10)
        form_layout.addWidget(spacer)
        self.save_button = QtWidgets.QPushButton('Save results')
        self.save_button.clicked.connect(self.save_last_results)
        self.save_button.setEnabled(False)
        form_layout.addWidget(self.save_button)
        form_layout.addStretch(1)
        # Create title label with bold, larger font
        log_title_label = QtWidgets.QLabel('Log')
        log_title_font = log_title_label.font()
        log_title_font.setPointSize(log_title_font.pointSize() + 2)
        log_title_font.setBold(True)
        log_title_label.setFont(log_title_font)
        log_title_label.setStyleSheet("QLabel { border: none; background: transparent; }")
        layout.addWidget(log_title_label)
        log_group = QtWidgets.QGroupBox()
        log_layout = QtWidgets.QVBoxLayout(log_group)
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        layout.addWidget(log_group, 0)
        return panel


    def _add_param_field(self, layout: QtWidgets.QVBoxLayout, label_text: str, default: str) -> QtWidgets.QLineEdit:
        row = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(label_text)
        label.setStyleSheet("QLabel { border: none; background: transparent; }")
        row.addWidget(label)
        edit = QtWidgets.QLineEdit(default)
        edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        row.addWidget(edit)
        layout.addLayout(row)
        return edit

    def log_message(self, message: str) -> None:
        self.log_text.append(f">> {message}")
        self.log_text.moveCursor(QtGui.QTextCursor.MoveOperation.End)

    def show_loading(self, message: str, progress: Optional[Tuple[int, int]] = None) -> None:
        """Show loading message with optional progress display.
        
        Args:
            message: Base loading message
            progress: Optional tuple of (current, total) for batch progress display
        """
        self._loading_base_message = message
        self._loading_progress = progress
        if not self.loading_label:
            return
        
        if progress:
            current, total = progress
            full_message = f"{message} [{current}/{total}]"
        else:
            full_message = message
            
        self.loading_label.setText(full_message)
        self._loading_spin_state = 0
        if not self._loading_timer.isActive():
            self._loading_timer.start(200)

        if self.loading_progress_bar:
            if progress:
                current, total = progress
                total = max(1, int(total))
                self.loading_progress_bar.setRange(0, total)
                self.loading_progress_bar.setValue(max(0, min(int(current), total)))
                self.loading_progress_bar.setVisible(True)
            else:
                self.loading_progress_bar.setVisible(False)
            
        # Show cancel button when loading starts
        if self.cancel_button:
            self.cancel_button.setVisible(True)

    def hide_loading(self) -> None:
        if self._loading_timer.isActive():
            self._loading_timer.stop()
        self._loading_progress = None
        if self.loading_label:
            self.loading_label.setText("Ready")
        if self.loading_progress_bar:
            self.loading_progress_bar.setVisible(False)
            self.loading_progress_bar.setRange(0, 100)
            self.loading_progress_bar.setValue(0)
        
        # Hide cancel button when loading ends
        if self.cancel_button:
            self.cancel_button.setVisible(False)

    def _animate_loading(self) -> None:
        if not self.loading_label:
            return
        dots = "." * (self._loading_spin_state % 4)
        
        if hasattr(self, '_loading_progress') and self._loading_progress:
            current, total = self._loading_progress
            full_message = f"{self._loading_base_message} [{current}/{total}]{dots}"
        else:
            full_message = f"{self._loading_base_message}{dots}"
            
        self.loading_label.setText(full_message)
        self._loading_spin_state += 1

    def update_scale_cutoffs(self, fine: Optional[int], coarse: Optional[int]) -> None:
        """Update scale cutoff fields, only if values are provided."""
        if fine is not None:
            self.min_input.setText(str(int(fine)))
        if coarse is not None:
            self.max_input.setText(str(int(coarse)))

    def _parse_analysis_field(self, field: QtWidgets.QLineEdit) -> Optional[int]:
        text = field.text().strip() if field else ""
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        if math.isnan(value):
            return None
        return int(value)

    def _set_unified_analysis_params(self, fine: Optional[int], coarse: Optional[int]) -> None:
        self._unified_analysis_params["fine"] = None if fine is None else int(fine)
        self._unified_analysis_params["coarse"] = None if coarse is None else int(coarse)

    def _on_per_image_params_toggled(self, checked: bool) -> None:
        if checked:
            # Uncheck global params (mutually exclusive)
            self.global_params_checkbox.blockSignals(True)
            self.global_params_checkbox.setChecked(False)
            self.global_params_checkbox.blockSignals(False)
            if hasattr(self, "dynamic_params_checkbox"):
                self.dynamic_params_checkbox.blockSignals(True)
                self.dynamic_params_checkbox.setChecked(False)
                self.dynamic_params_checkbox.blockSignals(False)
            self._use_unified_analysis = False
            self._analysis_mode = "per_image"
            
            # Capture current per-image UI values before switching
            fine = self._parse_analysis_field(self.min_input)
            coarse = self._parse_analysis_field(self.max_input)
            if fine is not None or coarse is not None:
                self.image_editor.store_current_analysis_params(fine, coarse)
            
            self.image_editor.on_unified_analysis_mode_changed(False)

    def _on_global_params_toggled(self, checked: bool) -> None:
        if checked:
            # Uncheck per-image params (mutually exclusive)
            self.per_image_checkbox.blockSignals(True)
            self.per_image_checkbox.setChecked(False)
            self.per_image_checkbox.blockSignals(False)
            if hasattr(self, "dynamic_params_checkbox"):
                self.dynamic_params_checkbox.blockSignals(True)
                self.dynamic_params_checkbox.setChecked(False)
                self.dynamic_params_checkbox.blockSignals(False)
            self._use_unified_analysis = True
            self._analysis_mode = "global"
            fine = self._parse_analysis_field(self.global_min_input)
            coarse = self._parse_analysis_field(self.global_max_input)
            self._set_unified_analysis_params(fine, coarse)
            # Expand global params section
            if self.global_params_section:
                self.global_params_section._toggle_button.setChecked(True)
                self.global_params_section._content.setVisible(True)
                self.global_params_section._toggle_button.setArrowType(QtCore.Qt.ArrowType.DownArrow)
        else:
            # If unchecking global, check per-image (ensure one is always selected)
            if not self.per_image_checkbox.isChecked() and not (hasattr(self, "dynamic_params_checkbox") and self.dynamic_params_checkbox.isChecked()):
                self.per_image_checkbox.setChecked(True)

    def _on_dynamic_params_toggled(self, checked: bool) -> None:
        if checked:
            self.per_image_checkbox.blockSignals(True)
            self.per_image_checkbox.setChecked(False)
            self.per_image_checkbox.blockSignals(False)
            self.global_params_checkbox.blockSignals(True)
            self.global_params_checkbox.setChecked(False)
            self.global_params_checkbox.blockSignals(False)
            self._use_unified_analysis = False
            self._analysis_mode = "dynamic"
            self.image_editor.on_unified_analysis_mode_changed(False)
            if self.dynamic_params_section:
                self.dynamic_params_section._toggle_button.setChecked(True)
                self.dynamic_params_section._content.setVisible(True)
                self.dynamic_params_section._toggle_button.setArrowType(QtCore.Qt.ArrowType.DownArrow)
        else:
            if not self.per_image_checkbox.isChecked() and not self.global_params_checkbox.isChecked():
                self.per_image_checkbox.setChecked(True)

    def _on_analysis_parameter_changed(self) -> None:
        fine = self._parse_analysis_field(self.min_input)
        coarse = self._parse_analysis_field(self.max_input)
        self.image_editor.store_current_analysis_params(fine, coarse)

    def _on_global_parameter_changed(self) -> None:
        if self._use_unified_analysis:
            fine = self._parse_analysis_field(self.global_min_input)
            coarse = self._parse_analysis_field(self.global_max_input)
            self._set_unified_analysis_params(fine, coarse)

    def is_unified_analysis_enabled(self) -> bool:
        return self._use_unified_analysis

    def get_unified_analysis_params(self) -> Dict[str, Optional[int]]:
        return dict(self._unified_analysis_params)

    def browse_for_image(self) -> None:
        if not self.path_edit:
            return
        current_text = self.path_edit.text().strip() if self.path_edit else ""
        start_dir = os.path.dirname(current_text) if current_text else os.getcwd()
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select image",
            start_dir,
            "All files (*.*)",
        )
        if path:
            self.path_edit.setText(path)
            self.load_image_to_editor()

    def load_image_to_editor(self) -> None:
        if not self.path_edit:
            return
        self.image_editor.load_from_path((self.path_edit.text().strip()))


    def _collect_analysis_settings(self) -> Optional[Dict[str, object]]:
        analysis_mode = "per_image"
        if hasattr(self, "dynamic_params_checkbox") and self.dynamic_params_checkbox.isChecked():
            analysis_mode = "dynamic"
        elif self.global_params_checkbox.isChecked():
            analysis_mode = "global"

        dynamic_min_r2 = 0.9985
        try:
            if analysis_mode == "global":
                min_size = self._parse_analysis_field(self.global_min_input)
                if min_size is None:
                    raise ValueError
                max_size = self._parse_analysis_field(self.global_max_input)
                num_sizes = self._parse_analysis_field(self.global_nsizes_input)
                num_offsets = self._parse_analysis_field(self.global_noff_input)
                if num_sizes is None or num_offsets is None:
                    raise ValueError
                if num_sizes <= 0 or num_offsets <= 0:
                    raise ValueError
                self.log_message(f"Using GLOBAL parameters: min={min_size}, max={max_size}, sizes={num_sizes}, offsets={num_offsets}")
            elif analysis_mode == "dynamic":
                if not hasattr(self, "dynamic_min_input") or self.dynamic_min_input is None:
                    raise ValueError
                min_size = self._parse_analysis_field(self.dynamic_min_input)
                if min_size is None:
                    raise ValueError
                max_size = self._parse_analysis_field(self.dynamic_max_input) if self.dynamic_max_input else None
                num_sizes = self._parse_analysis_field(self.dynamic_nsizes_input) if self.dynamic_nsizes_input else None
                num_offsets = self._parse_analysis_field(self.dynamic_noff_input) if self.dynamic_noff_input else None
                if num_sizes is None or num_offsets is None:
                    raise ValueError
                if num_sizes <= 0 or num_offsets <= 0:
                    raise ValueError
                dynamic_text = self.dynamic_min_r2_input.text().strip() if self.dynamic_min_r2_input else ""
                if dynamic_text:
                    dynamic_min_r2 = float(dynamic_text)
                self.log_message(
                    f"Using DYNAMIC parameters: min={min_size}, max={max_size}, sizes={num_sizes}, "
                    f"offsets={num_offsets}, minR2={dynamic_min_r2}"
                )
            else:  # per-image
                min_size = self._parse_analysis_field(self.min_input)
                if min_size is None:
                    raise ValueError
                max_size = self._parse_analysis_field(self.max_input)
                num_sizes = self._parse_analysis_field(self.nsizes_input)
                num_offsets = self._parse_analysis_field(self.noff_input)
                if num_sizes is None or num_offsets is None:
                    raise ValueError
                if num_sizes <= 0 or num_offsets <= 0:
                    raise ValueError
                self.log_message(
                    f"Using PER-IMAGE parameters: min={min_size}, max={max_size}, sizes={num_sizes}, offsets={num_offsets}"
                )
        except ValueError:
            self.log_message("Invalid analysis parameters")
            return

        use_global = analysis_mode == "global"
        use_dynamic = analysis_mode == "dynamic"

        if use_dynamic and not (0.0 < dynamic_min_r2 <= 1.0):
            self.log_message("Dynamic min R^2 must be between 0 and 1")
            return None

        if use_global:
            self._set_unified_analysis_params(min_size, max_size)
            self.image_editor.apply_unified_analysis_params(min_size, max_size)
        else:
            self.image_editor.store_current_analysis_params(min_size, max_size)

        return {
            "analysis_mode": analysis_mode,
            "min_size": min_size,
            "max_size": max_size,
            "num_sizes": num_sizes,
            "num_offsets": num_offsets,
            "dynamic_min_r2": dynamic_min_r2,
            "mode": self.mode_combo.currentText(),
        }

    def run_analysis(self) -> None:
        settings = self._collect_analysis_settings()
        if not settings:
            return

        target_dialog = AnalysisTargetDialog(
            self,
            original_available=self.image_editor.has_original_items(),
            jitter_available=self.image_editor.has_jitter_items(),
            tile_available=self.image_editor.has_tile_items(),
        )
        if target_dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            self.log_message("Analysis cancelled.")
            return
        selected_targets = target_dialog.get_targets()
        if not selected_targets:
            self.log_message("No analysis targets selected.")
            return

        items: List[Dict[str, object]] = []
        include_jitter = False
        include_tile = False
        if "original" in selected_targets:
            originals = self.image_editor.get_original_analysis_items()
            if originals:
                items.extend(originals)
        if "jitter" in selected_targets:
            jitter_items = self.image_editor.get_jitter_analysis_items()
            if jitter_items:
                highlight_dialog = JitterHighlightDialog(self, self._jitter_highlight_config, title="Jitter highlight options")
                if highlight_dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                    self.log_message("Jitter analysis cancelled before starting.")
                    return
                self._jitter_highlight_config = highlight_dialog.get_config()
                items.extend(jitter_items)
                include_jitter = True
            else:
                self.log_message("No jittered images available for analysis.")
        if "tile" in selected_targets:
            tile_items = self.image_editor.get_tile_analysis_items()
            if tile_items:
                highlight_dialog = JitterHighlightDialog(self, self._tile_highlight_config, title="Tile highlight options")
                if highlight_dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                    self.log_message("Tile analysis cancelled before starting.")
                    return
                self._tile_highlight_config = highlight_dialog.get_config()
                items.extend(tile_items)
                include_tile = True
            else:
                self.log_message("No tiled images available for analysis.")

        if not items:
            self.log_message("No images loaded")
            return

        include_tile = include_tile or any(item.get("analysis_target") == "tile" for item in items)

        mode = settings["mode"]
        min_size = settings["min_size"]
        max_size = settings["max_size"]
        num_sizes = settings["num_sizes"]
        num_offsets = settings["num_offsets"]
        analysis_mode = settings["analysis_mode"]
        dynamic_min_r2 = settings["dynamic_min_r2"]
        self.image_editor.reset_result_previews()
        self.save_button.setEnabled(False)
        self._last_context["batch"] = None
        self._last_context["parent_dir"] = None
        if len(items) == 1 and not include_jitter and not include_tile:
            item = items[0]
            image_path = item.get("path")
            if not image_path:
                self.log_message("No image selected")
                return
            processed_array = item.get("processed")
            if processed_array is not None:
                self.log_message("Using processed image from Image Editor")
            self.log_message("Running fractal analysis...")
            self.begin_operation()
            self.show_loading("Running fractal analysis...")
            item_fine = item.get("fine_cutoff")
            item_coarse = item.get("coarse_cutoff")
            effective_min = item_fine if item_fine is not None else min_size
            effective_max = item_coarse if item_coarse is not None else max_size
            worker = Worker(
                self._perform_analysis,
                image_path,
                processed_array,
                mode,
                effective_min,
                effective_max,
                num_sizes,
                num_offsets,
                analysis_mode,
                dynamic_min_r2,
                parent_subdir=item.get("analysis_parent"),
            )
            worker.signals.result.connect(self._on_analysis_result)
            worker.signals.error.connect(self._on_analysis_error)
            worker.signals.finished.connect(self.hide_loading)
            self.thread_pool.start(worker)
            return
        target_labels = ", ".join(t.title() for t in selected_targets)
        self.log_message(f"Running fractal analysis for {len(items)} image(s) ({target_labels})...")
        self.begin_operation()
        operation_id = self.get_current_operation_id()
        if include_jitter:
            self._pending_jitter_operations.add(operation_id)
        if include_tile:
            self._pending_tile_operations.add(operation_id)
        self.show_loading("Running fractal analysis...")
        worker = Worker(
            self._perform_batch_analysis,
            items,
            mode,
            min_size,
            max_size,
            num_sizes,
            num_offsets,
            analysis_mode,
            dynamic_min_r2,
            operation_id,
            progress_signal=True,
        )
        worker.signals.progress.connect(self._on_batch_progress)
        worker.signals.result.connect(self._on_batch_result)
        if include_jitter:
            worker.signals.result.connect(self._on_jitter_batch_result)
        if include_tile:
            worker.signals.result.connect(self._on_tile_batch_result)
        worker.signals.error.connect(self._on_analysis_error)
        worker.signals.finished.connect(self.hide_loading)
        self.thread_pool.start(worker)


    def _perform_batch_analysis(
        self,
        items: List[Dict[str, object]],
        mode: str,
        min_size: int,
        max_size: Optional[int],
        num_sizes: int,
        num_offsets: int,
        analysis_mode: str,
        dynamic_min_r2: float,
        operation_id: int,
        progress_callback=None,
    ) -> Dict[str, object]:
        batch_root = tempfile.mkdtemp(prefix="fracstack_batch_")
        results: List[Dict[str, object]] = []
        errors: List[Dict[str, str]] = []
        total_items = len(items)
        cancelled = False
        for position, item in enumerate(items, start=1):
            if self.is_cancel_requested():
                cancelled = True
                break
            image_path = item.get("path")
            index = item.get("index")
            processed_array = item.get("processed")
            name = os.path.basename(image_path) if image_path else f"image_{position:03d}"
            safe_base = self.image_editor._sanitize_output_base(os.path.splitext(name)[0]) if image_path else f"image_{position:03d}"
            parent_dir_name = item.get("analysis_parent") if isinstance(item, dict) else None
            parent_safe = None
            if isinstance(parent_dir_name, str) and parent_dir_name.strip():
                parent_safe = self.image_editor._sanitize_output_base(parent_dir_name)
            per_dir = os.path.join(batch_root, parent_safe, safe_base) if parent_safe else os.path.join(batch_root, safe_base)
            os.makedirs(per_dir, exist_ok=True)
            if progress_callback:
                progress_callback({"stage": "start", "index": position, "total": total_items, "file": name, "operation_id": operation_id})
            if not image_path:
                error_message = "Missing image path"
                errors.append({"file": name, "message": error_message})
                if progress_callback:
                    progress_callback({"stage": "error", "index": position, "total": total_items, "file": name, "error": error_message, "operation_id": operation_id})
                continue
            try:
                item_fine = item.get("fine_cutoff") if isinstance(item, dict) else None
                item_coarse = item.get("coarse_cutoff") if isinstance(item, dict) else None
                effective_min = item_fine if item_fine is not None else min_size
                effective_max = item_coarse if item_coarse is not None else max_size
                payload = self._perform_analysis(
                    image_path,
                    processed_array,
                    mode,
                    effective_min,
                    effective_max,
                    num_sizes,
                    num_offsets,
                    analysis_mode,
                    dynamic_min_r2,
                    override_save_dir=per_dir,
                    parent_subdir=parent_safe,
                )
            except Exception:
                error_message = traceback.format_exc()
                errors.append({"file": name, "message": error_message})
                if progress_callback:
                    progress_callback({"stage": "error", "index": position, "total": total_items, "file": name, "error": error_message, "operation_id": operation_id})
                continue
            result_info = {
                "index": index,
                "file": name,
                "per_dir": payload.get("per_dir", per_dir),
                "base": payload.get("base", safe_base),
                "df": payload.get("df"),
                "image_path": image_path,
                "parent_dir": payload.get("parent_dir", parent_safe),
                "jitter_distance": item.get("jitter_distance"),
                "distance_mode": item.get("distance_mode"),
                "analysis_target": item.get("analysis_target", "original"),
            }
            results.append(result_info)
            if self.is_cancel_requested():
                cancelled = True
                break
            if progress_callback:
                df = payload.get("df")
                d_value = None
                r2 = None
                if df is not None:
                    try:
                        if "d_value" in df.columns:
                            d_value = float(df.loc[0, "d_value"])
                        if "r2" in df.columns:
                            r2 = float(df.loc[0, "r2"])
                    except Exception:
                        d_value = None
                        r2 = None
                progress_callback({"stage": "done", "index": position, "total": total_items, "file": name, "d_value": d_value, "r2": r2, "operation_id": operation_id})
        return {
            "batch_root": batch_root,
            "results": results,
            "errors": errors,
            "total": total_items,
            "cancelled": cancelled,
            "operation_id": operation_id,
        }

    def _on_batch_result(self, payload: Dict[str, object]) -> None:
        # Check if this result is from a cancelled/outdated operation
        operation_id = payload.get("operation_id", -1)
        if operation_id != self.get_current_operation_id():
            self.log_message(f"Ignoring results from cancelled operation")
            return

        cancelled = bool(payload.get("cancelled"))
        if cancelled:
            self.log_message("Batch analysis cancelled by user")
            return  # Don't process partial results when cancelled
        
        results = payload.get("results") or []
        total = int(payload.get("total") or len(results))
        batch_root = payload.get("batch_root")
        for entry in results:
            index = entry.get("index")
            per_dir = entry.get("per_dir")
            base = entry.get("base") or "analysis"
            if isinstance(per_dir, str) and per_dir:
                self.image_editor.register_analysis_outputs(per_dir, base, index=index if isinstance(index, int) else None)
        errors = payload.get("errors") or []
        success = len(results)
        self._last_context["batch"] = {"root": batch_root, "items": results}
        self._last_context["base"] = None
        self._last_context["per_dir"] = None
        self._last_context["image_path"] = None
        self._last_context["parent_dir"] = None
        if success and isinstance(results[-1].get("per_dir"), str):
            self._last_context["per_dir"] = results[-1].get("per_dir")
            self._last_context["base"] = results[-1].get("base")
            self._last_context["parent_dir"] = results[-1].get("parent_dir")
        self.save_button.setEnabled(success > 0)
        self.log_message(f"Batch analysis complete: {success}/{total} images processed.")
        if isinstance(batch_root, str):
            self.log_message(f"Batch outputs stored in {batch_root}")
        
        # Play completion sound
        self._play_completion_sound()
        
        for entry in errors:
            file_name = entry.get("file", "Unknown file")
            message = entry.get("message", "Unknown error")
            self.log_message(f"Error for {file_name}: {message}")

    def _on_jitter_batch_result(self, payload: Dict[str, object]) -> None:
        operation_id = payload.get("operation_id", -1)
        if operation_id not in self._pending_jitter_operations:
            return
        self._pending_jitter_operations.discard(operation_id)
        results = payload.get("results") or []
        results = [entry for entry in results if entry.get("analysis_target") == "jitter"]
        if not results:
            return
        d_values: List[float] = []
        r2_values: List[float] = []
        paired_values: List[Tuple[float, float]] = []
        dist_d_pairs: List[Tuple[float, float]] = []
        dist_r_pairs: List[Tuple[float, float]] = []
        range_mode_present = False
        for entry in results:
            df = entry.get("df")
            if df is None:
                continue
            try:
                if hasattr(df, "empty") and df.empty:
                    continue
                d_val = None
                if "d_value" in df.columns:
                    d_raw = float(df.loc[df.index[0], "d_value"])
                    if math.isfinite(d_raw):
                        d_val = d_raw
                        d_values.append(d_raw)
                r_val = None
                if "r2" in df.columns:
                    r_raw = float(df.loc[df.index[0], "r2"])
                    if math.isfinite(r_raw):
                        r_val = r_raw
                        r2_values.append(r_raw)
                if d_val is not None and r_val is not None:
                    paired_values.append((d_val, r_val))
                distance = entry.get("jitter_distance")
                if distance is not None and math.isfinite(distance):
                    if d_val is not None:
                        dist_d_pairs.append((float(distance), d_val))
                    if r_val is not None:
                        dist_r_pairs.append((float(distance), r_val))
                if entry.get("distance_mode") == "range":
                    range_mode_present = True
            except Exception:
                continue
        if not d_values and not r2_values:
            self.log_message("Jitter analysis completed, but no D/R² values were produced.")
            self.image_editor.set_jitter_histogram_path(None)
            return
        include_distance_plots = range_mode_present and bool(dist_d_pairs or dist_r_pairs)
        try:
            hist_path = self._save_jitter_histograms(
                d_values,
                r2_values,
                paired_values,
                dist_d_pairs,
                dist_r_pairs,
                include_distance_plots=include_distance_plots,
            )
        except Exception as exc:
            self.log_message(f"Failed to create jitter histograms: {exc}")
            self.image_editor.set_jitter_histogram_path(None)
            return
        self.image_editor.set_jitter_histogram_path(hist_path)
        self.log_message("Jitter histogram tab updated.")
        self._apply_jitter_highlights(results)

    def _on_tile_batch_result(self, payload: Dict[str, object]) -> None:
        operation_id = payload.get("operation_id", -1)
        if operation_id not in self._pending_tile_operations:
            return
        self._pending_tile_operations.discard(operation_id)
        results = payload.get("results") or []
        results = [entry for entry in results if entry.get("analysis_target") == "tile"]
        if not results:
            return
        d_values: List[float] = []
        r2_values: List[float] = []
        paired_values: List[Tuple[float, float]] = []
        for entry in results:
            df = entry.get("df")
            if df is None:
                continue
            try:
                if hasattr(df, "empty") and df.empty:
                    continue
                d_val = None
                if "d_value" in df.columns:
                    d_raw = float(df.loc[df.index[0], "d_value"])
                    if math.isfinite(d_raw):
                        d_val = d_raw
                        d_values.append(d_raw)
                r_val = None
                if "r2" in df.columns:
                    r_raw = float(df.loc[df.index[0], "r2"])
                    if math.isfinite(r_raw):
                        r_val = r_raw
                        r2_values.append(r_raw)
                if d_val is not None and r_val is not None:
                    paired_values.append((d_val, r_val))
            except Exception:
                continue
        if not d_values and not r2_values:
            self.log_message("Tile analysis completed, but no D/R² values were produced.")
            self.image_editor.set_tile_histogram_path(None)
            return
        try:
            hist_path = self._save_jitter_histograms(
                d_values,
                r2_values,
                paired_values,
                [],
                [],
                include_distance_plots=False,
            )
        except Exception as exc:
            self.log_message(f"Failed to create tile histograms: {exc}")
            self.image_editor.set_tile_histogram_path(None)
            return
        self.image_editor.set_tile_histogram_path(hist_path)
        self.log_message("Tile histogram tab updated.")
        self._apply_tile_highlights(results)

    def _save_jitter_histograms(
        self,
        d_values: List[float],
        r2_values: List[float],
        paired_values: Optional[List[Tuple[float, float]]] = None,
        dist_d_pairs: Optional[List[Tuple[float, float]]] = None,
        dist_r_pairs: Optional[List[Tuple[float, float]]] = None,
        *,
        include_distance_plots: bool = False,
    ) -> str:
        has_distance_series = include_distance_plots and (
            (dist_d_pairs and len(dist_d_pairs) > 0) or (dist_r_pairs and len(dist_r_pairs) > 0)
        )
        total_plots = 3 + (2 if has_distance_series else 0)
        fig, axes = plt.subplots(1, total_plots, figsize=(5 * total_plots, 4))
        if total_plots == 1:
            axes = [axes]
        axes = np.atleast_1d(axes)
        ax_idx = 0

        def _plot_hist(ax, values: List[float], color: str, edge: str, title: str, xlabel: str) -> None:
            if values:
                ax.hist(values, bins=min(20, max(5, len(values) // 2)), color=color, edgecolor=edge)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, color="#bbbbbb")
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Count")

        def _plot_scatter(ax, xs: Sequence[float], ys: Sequence[float], color: str, edge: str) -> None:
            ax.scatter(xs, ys, c=color, edgecolors=edge, alpha=0.9, s=30)
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            x_range = max(x_max - x_min, 1e-4)
            y_range = max(y_max - y_min, 1e-4)
            x_pad = max(x_range * 0.1, 0.002)
            y_pad = max(y_range * 0.1, 0.002)
            ax.set_xlim(x_min - x_pad, x_max + x_pad)
            ax.set_ylim(y_min - y_pad, y_max + y_pad)

        # D histogram
        d_ax = axes[ax_idx]
        _plot_hist(d_ax, d_values, "#4caf50", "#1b5e20", "Jitter D-value Distribution", "D value")
        ax_idx += 1

        # R² histogram
        r2_ax = axes[ax_idx]
        _plot_hist(r2_ax, r2_values, "#2196f3", "#0d47a1", "Jitter R² Distribution", "R² value")
        ax_idx += 1

        # D vs R² scatter
        scatter_ax = axes[ax_idx]
        if paired_values:
            xs, ys = zip(*paired_values)
            _plot_scatter(scatter_ax, xs, ys, "#ff9800", "#bf360c")
        else:
            scatter_ax.text(0.5, 0.5, "No paired data", ha="center", va="center", transform=scatter_ax.transAxes, color="#bbbbbb")
        scatter_ax.set_title("Jitter D vs R²")
        scatter_ax.set_xlabel("D value")
        scatter_ax.set_ylabel("R² value")
        ax_idx += 1

        if has_distance_series:
            dist_d_ax = axes[ax_idx]
            if dist_d_pairs:
                xs, ys = zip(*dist_d_pairs)
                _plot_scatter(dist_d_ax, xs, ys, "#ab47bc", "#6a1b9a")
            else:
                dist_d_ax.text(0.5, 0.5, "No distance data", ha="center", va="center", transform=dist_d_ax.transAxes, color="#bbbbbb")
            dist_d_ax.set_title("Jitter Distance vs D")
            dist_d_ax.set_xlabel("Jitter distance (px)")
            dist_d_ax.set_ylabel("D value")
            ax_idx += 1

            dist_r_ax = axes[ax_idx]
            if dist_r_pairs:
                xs, ys = zip(*dist_r_pairs)
                _plot_scatter(dist_r_ax, xs, ys, "#ff7043", "#bf360c")
            else:
                dist_r_ax.text(0.5, 0.5, "No distance data", ha="center", va="center", transform=dist_r_ax.transAxes, color="#bbbbbb")
            dist_r_ax.set_title("Jitter Distance vs R²")
            dist_r_ax.set_xlabel("Jitter distance (px)")
            dist_r_ax.set_ylabel("R² value")

        fig.tight_layout()
        temp_dir = tempfile.mkdtemp(prefix="fracstack_jitter_hist_")
        path = os.path.join(temp_dir, "jitter_hist.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def _apply_jitter_highlights(self, results: List[Dict[str, object]]) -> None:
        config = getattr(self, "_jitter_highlight_config", {"mode": "none"})
        mode = config.get("mode", "none")
        if mode == "none":
            self.image_editor.set_jitter_highlight_indices(set())
            return
        metric_key = config.get("metric", "r2")
        d_enabled = bool(config.get("d_range_enabled"))
        d_min = float(config.get("d_min", 0.0) or 0.0)
        d_max = float(config.get("d_max", 3.0) or 3.0)

        metric_data: List[Dict[str, object]] = []
        for entry in results:
            idx = entry.get("index")
            if not isinstance(idx, int):
                continue
            df = entry.get("df")
            d_value = None
            r_value = None
            if df is not None:
                try:
                    if "d_value" in df.columns:
                        d_value = float(df.loc[df.index[0], "d_value"])
                    if "r2" in df.columns:
                        r_value = float(df.loc[df.index[0], "r2"])
                except Exception:
                    d_value = None
                    r_value = None
            if d_enabled:
                if d_value is None or not (d_min <= d_value <= d_max):
                    continue
            metric_data.append({"index": idx, "d": d_value, "r2": r_value})

        if not metric_data:
            self.image_editor.set_jitter_highlight_indices(set())
            self.log_message("Highlight filter matched no jittered images.")
            return

        def metric_value(entry: Dict[str, object]) -> float:
            value = entry.get(metric_key)
            if value is None or not math.isfinite(value):
                return float("-inf")
            return float(value)

        metric_data.sort(key=metric_value, reverse=True)
        if mode == "top_n":
            count = int(config.get("value") or 0)
        elif mode == "top_percent":
            percent = float(config.get("value") or 0.0)
            count = max(1, int(math.floor(len(metric_data) * (percent / 100.0))))
        else:
            count = 0
        count = max(0, min(count, len(metric_data)))
        highlighted = [entry["index"] for entry in metric_data[:count]] if count > 0 else []
        self.image_editor.set_jitter_highlight_indices(highlighted)
        if highlighted:
            self.log_message(f"Highlighted {len(highlighted)} jittered image(s) based on {metric_key.upper()} ranking.")
        else:
            self.log_message("No jittered images were highlighted.")

    def _apply_tile_highlights(self, results: List[Dict[str, object]]) -> None:
        config = getattr(self, "_tile_highlight_config", {"mode": "none"})
        mode = config.get("mode", "none")
        if mode == "none":
            self.image_editor.set_tile_highlight_indices(set())
            return
        metric_key = config.get("metric", "r2")
        d_enabled = bool(config.get("d_range_enabled"))
        d_min = float(config.get("d_min", 0.0) or 0.0)
        d_max = float(config.get("d_max", 3.0) or 3.0)

        metric_data: List[Dict[str, object]] = []
        for entry in results:
            idx = entry.get("index")
            if not isinstance(idx, int):
                continue
            df = entry.get("df")
            d_value = None
            r_value = None
            if df is not None:
                try:
                    if "d_value" in df.columns:
                        d_value = float(df.loc[df.index[0], "d_value"])
                    if "r2" in df.columns:
                        r_value = float(df.loc[df.index[0], "r2"])
                except Exception:
                    d_value = None
                    r_value = None
            if d_enabled:
                if d_value is None or not (d_min <= d_value <= d_max):
                    continue
            metric_data.append({"index": idx, "d": d_value, "r2": r_value})

        if not metric_data:
            self.image_editor.set_tile_highlight_indices(set())
            self.log_message("Highlight filter matched no tiled images.")
            return

        def metric_value(entry: Dict[str, object]) -> float:
            value = entry.get(metric_key)
            if value is None or not math.isfinite(value):
                return float("-inf")
            return float(value)

        metric_data.sort(key=metric_value, reverse=True)
        if mode == "top_n":
            count = int(config.get("value") or 0)
        elif mode == "top_percent":
            percent = float(config.get("value") or 0.0)
            count = max(1, int(math.floor(len(metric_data) * (percent / 100.0))))
        else:
            count = 0
        count = max(0, min(count, len(metric_data)))
        highlighted = [entry["index"] for entry in metric_data[:count]] if count > 0 else []
        self.image_editor.set_tile_highlight_indices(highlighted)
        if highlighted:
            self.log_message(f"Highlighted {len(highlighted)} tiled image(s) based on {metric_key.upper()} ranking.")
        else:
            self.log_message("No tiled images were highlighted.")

    def _on_batch_progress(self, update: object) -> None:
        if not isinstance(update, dict):
            self.log_message(str(update))
            return
        
        # Ignore progress from cancelled/outdated operations
        operation_id = update.get("operation_id", -1)
        if operation_id != self.get_current_operation_id():
            return
        
        stage = update.get("stage")
        index = update.get("index")
        total = update.get("total")
        name = update.get("file")
        if stage == "start":
            # Update loading display with progress
            self.show_loading("Running fractal analysis", progress=(index, total))
            self.log_message(f"[{index}/{total}] Processing {name}...")
            return
        if stage == "done":
            # Update loading display with progress
            self.show_loading("Running fractal analysis", progress=(index, total))
            d_value = update.get("d_value")
            r2 = update.get("r2")
            metrics = []
            if isinstance(d_value, (int, float)) and not (isinstance(d_value, float) and np.isnan(d_value)):
                metrics.append(f"D={d_value:.4f}")
            if isinstance(r2, (int, float)) and not (isinstance(r2, float) and np.isnan(r2)):
                metrics.append(f"R^2={r2:.4f}")
            suffix = f" ({', '.join(metrics)})" if metrics else ""
            self.log_message(f"[{index}/{total}] Finished {name}{suffix}")
            return
        if stage == "error":
            # Update loading display with progress
            self.show_loading("Running fractal analysis", progress=(index, total))
            error_message = update.get("error") or "Unknown error"
            self.log_message(f"[{index}/{total}] Failed {name}: {error_message}")
            return
        message = update.get("message")
        if message:
            self.log_message(str(message))

    def _perform_analysis(
        self,
        image_path: str,
        processed_array: Optional[np.ndarray],
        mode: str,
        min_size: int,
        max_size: Optional[int],
        num_sizes: int,
        num_offsets: int,
        analysis_mode: str,
        dynamic_min_r2: float,
        override_save_dir: Optional[str] = None,
        parent_subdir: Optional[str] = None,
    ) -> Dict[str, object]:
        base = os.path.splitext(os.path.basename(image_path))[0] or "analysis"
        parent_safe = None
        if isinstance(parent_subdir, str) and parent_subdir.strip():
            parent_safe = self.image_editor._sanitize_output_base(parent_subdir)
        if override_save_dir:
            per_dir = override_save_dir
            os.makedirs(per_dir, exist_ok=True)
        else:
            temp_root = tempfile.mkdtemp(prefix="fracstack_")
            per_dir = os.path.join(temp_root, parent_safe, base) if parent_safe else os.path.join(temp_root, base)
            os.makedirs(per_dir, exist_ok=True)
        pad_factor = 1.5
        use_dynamic = analysis_mode == "dynamic"
        dynamic_params = None
        if use_dynamic:
            dynamic_params = {
                "global_min_size": min_size,
                "global_max_size": max_size,
                "min_decade_span": 1.0,
                "min_points": 10,
                "num_sizes": num_sizes,
                "num_offsets": num_offsets,
                "show_progress": False,
                "stretch": True,
                "min_R2": dynamic_min_r2,
                "pad_factor": pad_factor,
                "use_plateau_detection": False,
                "plateau_window": 4,
                "plateau_tol": 0.01,
                "plateau_method": "pairwise_first",
                "pairwise_tol": 0.01,
                "use_occupancy_filter": False,
                "occ_low": 0.05,
                "occ_high": 0.95,
                "verbose": False,
            }
        old_show = plt.show
        try:
            plt.show = lambda *a, **k: None
            analysis_kwargs = dict(
                save_path=per_dir,
                save_output=True,
                mode=mode,
                invert=False,
                threshold="min",
                edge_detection=False,
                pad_factor=pad_factor,
                min_size=min_size,
                max_size=max_size,
                num_sizes=num_sizes,
                num_offsets=num_offsets,
                show_image=False,
                plot_objects=True,
                image_info=True,
                criteria=None,
                use_min_count=True,
                seed=None,
                use_weighted_fit=False,
                use_bootstrap_ci=False,
            )
            if processed_array is not None:
                df = analyze_image(
                    image_path=None,
                    input_array=processed_array,
                    **analysis_kwargs,
                )
            else:
                df = analyze_image(
                    image_path=image_path,
                    input_array=None,
                    **analysis_kwargs,
                )
        finally:
            plt.show = old_show
            plt.close("all")
        dynamic_result = None
        if use_dynamic:
            dynamic_array = None
            if processed_array is not None:
                dynamic_array = processed_array
            else:
                threshold_path = os.path.join(per_dir, f"{base}_thresholded.tif")
                if os.path.exists(threshold_path):
                    try:
                        with Image.open(threshold_path) as img:
                            dynamic_array = np.array(img)
                    except Exception:
                        dynamic_array = None
            if dynamic_array is not None:
                if dynamic_array.ndim == 3:
                    dynamic_array = dynamic_array[..., 0]
                dynamic_array = (dynamic_array > 0).astype(np.uint8)
                try:
                    dynamic_result = dynamic_boxcount(
                        dynamic_array,
                        mode=mode,
                        use_min_count=True,
                        seed=None,
                        use_bootstrap_ci=False,
                        **dynamic_params,
                    )
                except Exception:
                    dynamic_result = {"error": traceback.format_exc()}
            else:
                dynamic_result = {"error": "Dynamic array could not be prepared"}

            if isinstance(dynamic_result, dict) and "error" not in dynamic_result:
                if df is not None and not df.empty:
                    df.loc[df.index[0], "d_value"] = dynamic_result.get("D_value", df.loc[df.index[0], "d_value"])
                    df.loc[df.index[0], "r2"] = dynamic_result.get("R2", df.loc[df.index[0], "r2"])
                    optimal_range = dynamic_result.get("optimal_range")
                    if optimal_range:
                        if "min_box_size" in df.columns:
                            df.loc[df.index[0], "min_box_size"] = optimal_range[0]
                        else:
                            df.loc[df.index[0], "min_box_size"] = optimal_range[0]
                        if "max_box_size" in df.columns:
                            df.loc[df.index[0], "max_box_size"] = optimal_range[1]
                        else:
                            df.loc[df.index[0], "max_box_size"] = optimal_range[1]
                    if "ci_low" in df.columns and "confidence_interval" in dynamic_result:
                        df.loc[df.index[0], "ci_low"] = dynamic_result["confidence_interval"][0]
                    if "ci_high" in df.columns and "confidence_interval" in dynamic_result:
                        df.loc[df.index[0], "ci_high"] = dynamic_result["confidence_interval"][1]
                scaling_plot_path = os.path.join(per_dir, f"{base}_scaling_plot.png")
                global_sizes = np.array(dynamic_result.get("global_sizes", []), dtype=float)
                global_measures = np.array(dynamic_result.get("global_measures", []), dtype=float)
                optimal_sizes = np.array(dynamic_result.get("optimal_sizes", []), dtype=float)
                optimal_measures = np.array(dynamic_result.get("optimal_measures", []), dtype=float)
                if global_sizes.size and global_measures.size and optimal_sizes.size and optimal_measures.size:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.scatter(np.log10(global_sizes), np.log10(global_measures), color="lightgray", alpha=0.4, label="All data")
                    ax.scatter(np.log10(optimal_sizes), np.log10(optimal_measures), color="red", s=40, label="Optimal range")
                    coeffs = np.polyfit(np.log10(optimal_sizes), np.log10(optimal_measures), 1)
                    ax.plot(np.log10(optimal_sizes), coeffs[0] * np.log10(optimal_sizes) + coeffs[1], color="red", linewidth=2)
                    ax.set_xlabel("log10(Box size)")
                    ax.set_ylabel("log10(Measure)")
                    ax.set_title(f"Dynamic Scaling Plot (D = {dynamic_result['D_value']:.3f}, R² = {dynamic_result['R2']:.4f})")
                    ax.legend()
                    ax.grid(alpha=0.3)
                    fig.tight_layout()
                    fig.savefig(scaling_plot_path, dpi=150, bbox_inches="tight")
                    plt.close(fig)
        return {
            "df": df,
            "per_dir": per_dir,
            "base": base,
            "image_path": image_path,
            "parent_dir": parent_safe,
            "dynamic_result": dynamic_result,
        }

    def _on_analysis_result(self, payload: Dict[str, object]) -> None:
        image_path = payload.get("image_path")
        if isinstance(image_path, str):
            self._last_context["image_path"] = image_path
        self._last_context["batch"] = None
        parent_dir = payload.get("parent_dir")
        self._last_context["parent_dir"] = parent_dir if isinstance(parent_dir, str) else None
        per_dir = payload.get("per_dir")
        base = payload.get("base")
        if isinstance(per_dir, str) and isinstance(base, str):
            self.image_editor.register_analysis_outputs(per_dir, base)
            self._last_context["per_dir"] = per_dir
            self._last_context["base"] = base
        df = payload.get("df")
        if df is not None:
            try:
                d_value = float(df.loc[0, "d_value"]) if "d_value" in df.columns else float("nan")
                r2 = float(df.loc[0, "r2"]) if "r2" in df.columns else float("nan")
                self.log_message(f"Done. D = {d_value:.4f}, R^2 = {r2:.6f}")
            except Exception:
                self.log_message("Analysis complete.")
        else:
            self.log_message("Analysis complete.")
        self.save_button.setEnabled(True)
        
        # Play completion sound
        self._play_completion_sound()

    def _on_analysis_error(self, tb: str) -> None:
        self.log_message(f"Error during analysis:\r\n{tb}")

    def save_last_results(self) -> None:
        jitter_available = self.image_editor.has_jitter_items()
        tile_available = self.image_editor.has_tile_items()
        jitter_highlights = self.image_editor.get_jitter_highlight_indices()
        tile_highlights = self.image_editor.get_tile_highlight_indices()
        dialog = SaveOptionsDialog(
            self,
            self._save_figure_preferences,
            jitter_available=jitter_available,
            highlight_available=bool(jitter_highlights),
            tile_available=tile_available,
            tile_highlight_available=bool(tile_highlights),
        )
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            self.log_message("Save cancelled.")
            return
        options = dialog.get_options()
        selected_labels = options.get("figures") or []
        jitter_mode = options.get("jitter_mode", "all")
        tile_mode = options.get("tile_mode", "all")
        jitter_top_n = int(options.get("jitter_top_n", 0) or 0)
        tile_top_n = int(options.get("tile_top_n", 0) or 0)
        include_jitter_hist = "Jitter Histograms" in selected_labels
        figure_labels_to_copy = [label for label in selected_labels if label != "Jitter Histograms"]
        jitter_histogram_path = self.image_editor.jitter_histogram_path
        if not selected_labels:
            self.log_message("No figures selected to save")
            return
        for label in self._save_figure_preferences.keys():
            self._save_figure_preferences[label] = label in selected_labels
        jitter_highlights = self.image_editor.get_jitter_highlight_indices()
        tile_highlights = self.image_editor.get_tile_highlight_indices()
        jitter_highlights_ordered = self.image_editor.get_jitter_highlight_ordered_indices()
        tile_highlights_ordered = self.image_editor.get_tile_highlight_ordered_indices()
        jitter_top_n_indices = set(jitter_highlights_ordered[:max(0, jitter_top_n)])
        tile_top_n_indices = set(tile_highlights_ordered[:max(0, tile_top_n)])

        def should_include(index: Optional[int]) -> bool:
            if index is None or not isinstance(index, int):
                return True
            if self.image_editor.is_jitter_index(index):
                if not jitter_available:
                    return True
                if jitter_mode == "all":
                    return True
                if jitter_mode == "highlighted":
                    return index in jitter_highlights
                if jitter_mode == "top_n":
                    return index in jitter_top_n_indices
                return False
            if self.image_editor.is_tile_index(index):
                if not tile_available:
                    return True
                if tile_mode == "all":
                    return True
                if tile_mode == "highlighted":
                    return index in tile_highlights
                if tile_mode == "top_n":
                    return index in tile_top_n_indices
                return False
            return True

        batch_context = self._last_context.get("batch")
        if isinstance(batch_context, dict):
            items = batch_context.get("items") or []
            if not items:
                self.log_message("No analysis results available to save")
                return
            # Open folder selection dialog
            default_dir = self._last_save_directory if self._last_save_directory and os.path.isdir(self._last_save_directory) else os.path.join(os.path.expanduser("~"), "FracStackOutputs")
            target_root = QtWidgets.QFileDialog.getExistingDirectory(
                self, 
                "Select output folder", 
                default_dir
            )
            if not target_root:
                return  # User cancelled
            os.makedirs(target_root, exist_ok=True)
            self._last_save_directory = target_root
            saved_any = False
            saved_highlighted_jitter = False
            skipped_jitter = False
            saved_highlighted_tile = False
            skipped_tile = False
            for entry in items:
                per_dir = entry.get("per_dir")
                base = entry.get("base") or "analysis"
                index = entry.get("index")
                parent_dir = entry.get("parent_dir")
                if not should_include(index):
                    if jitter_mode in {"highlighted", "top_n"} and isinstance(index, int) and self.image_editor.is_jitter_index(index):
                        skipped_jitter = True
                    if tile_mode in {"highlighted", "top_n"} and isinstance(index, int) and self.image_editor.is_tile_index(index):
                        skipped_tile = True
                    continue
                if not per_dir or not os.path.isdir(per_dir):
                    continue
                dest_dir = os.path.join(target_root, parent_dir, base) if isinstance(parent_dir, str) and parent_dir else os.path.join(target_root, base)
                os.makedirs(dest_dir, exist_ok=True)
                outputs = self.image_editor.get_analysis_outputs_for_index(index if isinstance(index, int) else self.image_editor.current_batch_index)
                for label in figure_labels_to_copy:
                    path = outputs.get(label)
                    if path and os.path.exists(path):
                        try:
                            shutil.copy2(path, os.path.join(dest_dir, os.path.basename(path)))
                            saved_any = True
                            if jitter_mode in {"highlighted", "top_n"} and isinstance(index, int) and self.image_editor.is_jitter_index(index):
                                saved_highlighted_jitter = True
                            if tile_mode in {"highlighted", "top_n"} and isinstance(index, int) and self.image_editor.is_tile_index(index):
                                saved_highlighted_tile = True
                        except Exception as exc:
                            self.log_message(f"Failed to copy {label} for {base}: {exc}")
            if include_jitter_hist:
                if isinstance(jitter_histogram_path, str) and os.path.exists(jitter_histogram_path):
                    try:
                        shutil.copy2(jitter_histogram_path, os.path.join(target_root, os.path.basename(jitter_histogram_path)))
                        saved_any = True
                    except Exception as exc:
                        self.log_message(f"Failed to copy Jitter Histograms: {exc}")
                else:
                    self.log_message("Jitter Histograms selected, but no jitter histogram is currently available.")
            if saved_any:
                self.log_message(f"Saved batch results to {target_root}")
                if jitter_mode in {"highlighted", "top_n"} and not saved_highlighted_jitter and skipped_jitter:
                    mode_text = "top-N highlight" if jitter_mode == "top_n" else "highlight"
                    self.log_message(f"No jittered images matched the {mode_text} filter; saved only non-jitter results.")
                if tile_mode in {"highlighted", "top_n"} and not saved_highlighted_tile and skipped_tile:
                    mode_text = "top-N highlight" if tile_mode == "top_n" else "highlight"
                    self.log_message(f"No tiled images matched the {mode_text} filter; saved only other results.")
                self.save_button.setEnabled(True)
            else:
                self.log_message("No figure outputs matched the selected save filters.")
            return
        per_dir = self._last_context.get("per_dir")
        base = self._last_context.get("base") or "analysis"
        if not per_dir or not os.path.isdir(per_dir):
            self.log_message("No analysis results available to save")
            return
        # Open folder selection dialog
        default_dir = self._last_save_directory if self._last_save_directory and os.path.isdir(self._last_save_directory) else (os.path.dirname(per_dir) if per_dir else os.path.join(os.path.expanduser("~"), "FracStackOutputs"))
        target_root = QtWidgets.QFileDialog.getExistingDirectory(
            self, 
            "Select output folder", 
            default_dir
        )
        if not target_root:
            return  # User cancelled
        self._last_save_directory = target_root
        parent_dir = self._last_context.get("parent_dir")
        dest_dir = os.path.join(target_root, parent_dir, base) if isinstance(parent_dir, str) and parent_dir else os.path.join(target_root, base)
        os.makedirs(dest_dir, exist_ok=True)
        index = self.image_editor.current_batch_index
        if not should_include(index):
            if jitter_mode in {"highlighted", "top_n"} and self.image_editor.is_jitter_index(index):
                if jitter_mode == "top_n":
                    self.log_message("Current jittered image is not in the selected top-N highlighted set; nothing was saved.")
                else:
                    self.log_message("Current jittered image is not highlighted; nothing was saved.")
            elif tile_mode in {"highlighted", "top_n"} and self.image_editor.is_tile_index(index):
                if tile_mode == "top_n":
                    self.log_message("Current tiled image is not in the selected top-N highlighted set; nothing was saved.")
                else:
                    self.log_message("Current tiled image is not highlighted; nothing was saved.")
            else:
                self.log_message("Selected filters skipped the current image; nothing was saved.")
            return
        outputs = self.image_editor.get_analysis_outputs_for_index(index)
        copied = False
        saved_highlighted_jitter = False
        saved_highlighted_tile = False
        for label in figure_labels_to_copy:
            path = outputs.get(label)
            if path and os.path.exists(path):
                try:
                    shutil.copy2(path, os.path.join(dest_dir, os.path.basename(path)))
                    copied = True
                    if jitter_mode in {"highlighted", "top_n"} and self.image_editor.is_jitter_index(index):
                        saved_highlighted_jitter = True
                    if tile_mode in {"highlighted", "top_n"} and self.image_editor.is_tile_index(index):
                        saved_highlighted_tile = True
                except Exception as exc:
                    self.log_message(f"Failed to copy {label}: {exc}")
        if include_jitter_hist:
            if isinstance(jitter_histogram_path, str) and os.path.exists(jitter_histogram_path):
                try:
                    shutil.copy2(jitter_histogram_path, os.path.join(dest_dir, os.path.basename(jitter_histogram_path)))
                    copied = True
                except Exception as exc:
                    self.log_message(f"Failed to copy Jitter Histograms: {exc}")
            else:
                self.log_message("Jitter Histograms selected, but no jitter histogram is currently available.")
        if copied:
            self.log_message(f"Saved results to {dest_dir}")
            if jitter_mode in {"highlighted", "top_n"} and not saved_highlighted_jitter:
                mode_text = "top-N highlight" if jitter_mode == "top_n" else "highlight"
                self.log_message(f"No jittered images matched the {mode_text} filter; saved originals only.")
            if tile_mode in {"highlighted", "top_n"} and not saved_highlighted_tile:
                mode_text = "top-N highlight" if tile_mode == "top_n" else "highlight"
                self.log_message(f"No tiled images matched the {mode_text} filter; saved originals only.")
            self.save_button.setEnabled(True)
        else:
            self.log_message("No matching result figures found to save")

def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    # Create a custom splash screen widget for better control
    splash = QtWidgets.QWidget()
    splash.setFixedSize(500, 400)
    splash.setWindowFlags(QtCore.Qt.WindowType.SplashScreen | QtCore.Qt.WindowType.FramelessWindowHint | QtCore.Qt.WindowType.WindowStaysOnTopHint)
    splash.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
    splash.setWindowOpacity(1)
    # Add a semi-transparent background so it's visible
    splash.setStyleSheet("""
        QWidget {
            background-color: rgba(10, 10, 10, 220);
            border-radius: 15px;
        }
    """)
    # No background styling - completely transparent window
    # Set application/window icon
    try:
        if getattr(sys, "frozen", False):
            base_path = sys._MEIPASS  # type: ignore[attr-defined]
            icon_path_ico = os.path.join(base_path, "fracstack.ico")
        else:
            base_path = os.path.dirname(__file__)
            icon_path_ico = os.path.join(base_path, "icons", "fracstack.ico")
        if os.path.exists(icon_path_ico):
            app.setWindowIcon(QtGui.QIcon(icon_path_ico))
    except Exception:
        pass

    # Create layout for splash screen content
    layout = QtWidgets.QVBoxLayout(splash)
    layout.setContentsMargins(20, 20, 20, 20)
    layout.setSpacing(1)
    # Add app icon (if available) or create a simple icon
    icon_label = QtWidgets.QLabel()
    icon_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    # Try to load the splash logo from app/fracstacklogo.png (dev and frozen), fallback to text if not available
    try:
        if getattr(sys, 'frozen', False):
            # Running in a PyInstaller bundle: logo is bundled at the top level
            base_path = sys._MEIPASS  # type: ignore[attr-defined]
        else:
            # Running in development: logo is in app/ next to this file
            base_path = os.path.dirname(__file__)
        logo_path = os.path.join(base_path, "fracstacklogo.png")
        if os.path.exists(logo_path):
            icon_pixmap = QtGui.QPixmap(logo_path)
            icon_pixmap = icon_pixmap.scaled(
                300,
                300,
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            icon_label.setPixmap(icon_pixmap)
        else:
            # Fallback: create a simple text icon
            icon_label.setText("🔬")
            icon_label.setStyleSheet("font-size: 120px; color: #d0d0d0;")
    except Exception as e:
        # Fallback with error info for debugging
        icon_label.setText("🔬")
        icon_label.setStyleSheet("font-size: 120px; color: #d0d0d0;")
        print(f"Splash screen icon loading failed: {e}")
    layout.addWidget(icon_label)
    # Add a nice progress bar with descriptive text inside
    progress_bar = QtWidgets.QProgressBar()
    progress_bar.setRange(0, 100)
    progress_bar.setValue(0)
    progress_bar.setTextVisible(True)
    progress_bar.setStyleSheet("""
        QProgressBar {
            border: none;
            text-align: center;
            background-color: rgba(26, 26, 26, 200);
            height: 30px;
            border-radius: 10px;
            font-size: 12px;
            font-weight: bold;
            color: #000000;
        }
        QProgressBar::chunk {
            background-color: #ffffff;
            border-radius: 10px;
            margin: 0px;
            border: none;
        }
    """)
    layout.addWidget(progress_bar)
    # Center the splash screen on screen
    screen = QtWidgets.QApplication.primaryScreen().geometry()
    splash.move(screen.center() - splash.rect().center())
    splash.show()
    app.processEvents()
    # Simulate loading with progress updates
    loading_steps = [
        ("Initializing...", 20),
        ("Loading modules...", 40),
        ("Preparing interface...", 60),
        ("Almost ready...", 80),
        ("Ready!", 100)
    ]
    for step_text, progress_value in loading_steps:
        progress_bar.setFormat(f"{step_text} - {progress_value}%")
        progress_bar.setValue(progress_value)
        app.processEvents()
        QtCore.QThread.msleep(300)
    # Create main window
    window = FracStackWindow()
    # Hide splash screen and show main window
    splash.close()
    window.show()
    sys.exit(app.exec())
if __name__ == "__main__":
    main()
