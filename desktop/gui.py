#!/usr/bin/env python3
"""Tkinter control panel for the PC visual demo.

The reference project used a fake "cheat plugin" window whose Apply button
showed an anti-cheat warning.  This version keeps the explanatory flow but
turns the main action into a real preview, with no admin prompt and no
"injection" wording.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from core.config import CAPTURE_SOURCES, ConfigError, load_config, override_config
from core.links import LinkError, open_official_page
from core.logger import setup_logging
from data import messages

logger = logging.getLogger(__name__)


class LockerGUI:
    def __init__(self, root: tk.Tk, config) -> None:
        self.root = root
        self.config = config
        self.worker: threading.Thread | None = None
        self.stop_event: threading.Event | None = None
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._append_log(messages.GUI_NOTICE_TEXT)
        self.root.after(100, self._drain_events)

    # ---------------------------------------------------------------- layout
    def _build(self) -> None:
        self.root.title(f"{self.config.name} {self.config.version} · 视觉演示（非外挂）")
        self.root.geometry("820x560")
        self.root.minsize(720, 480)

        style = ttk.Style()
        style.configure("Status.TLabel", padding=4)

        form = ttk.LabelFrame(self.root, text="采集与检测", padding=10)
        form.pack(fill="x", padx=12, pady=(12, 6))

        self.source_var = tk.StringVar(value=self.config.capture.source)
        self.file_var = tk.StringVar(value=self.config.capture.file)
        self.model_var = tk.StringVar(value=self.config.detector.model)
        self.conf_var = tk.DoubleVar(value=self.config.detector.conf)
        self.center_var = tk.BooleanVar(value=self.config.preview.draw_center)
        self.record_var = tk.StringVar(value=self.config.preview.record)

        ttk.Label(form, text="画面源").grid(row=0, column=0, sticky="w", padx=(0, 8))
        source_box = ttk.Combobox(
            form,
            textvariable=self.source_var,
            values=CAPTURE_SOURCES,
            state="readonly",
            width=10,
        )
        source_box.grid(row=0, column=1, sticky="w")
        ttk.Label(
            form, text="obs=OBS 虚拟摄像头  window=窗口  screen=屏幕  file=文件"
        ).grid(row=0, column=2, columnspan=2, sticky="w", padx=8)

        ttk.Label(form, text="文件/视频").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(form, textvariable=self.file_var, width=52).grid(
            row=1, column=1, columnspan=3, sticky="we", pady=4
        )
        ttk.Button(form, text="浏览…", command=self._pick_file).grid(
            row=1, column=4, sticky="e", padx=(6, 0)
        )

        ttk.Label(form, text="ONNX 模型").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(form, textvariable=self.model_var, width=52).grid(
            row=2, column=1, columnspan=3, sticky="we", pady=4
        )
        ttk.Button(form, text="浏览…", command=self._pick_model).grid(
            row=2, column=4, sticky="e", padx=(6, 0)
        )

        ttk.Label(form, text="置信度").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Scale(
            form,
            from_=0.05,
            to=0.95,
            variable=self.conf_var,
            orient=tk.HORIZONTAL,
            length=220,
        ).grid(row=3, column=1, columnspan=2, sticky="we", pady=4)
        ttk.Label(form, textvariable=self.conf_var, width=5).grid(
            row=3, column=3, sticky="w"
        )

        ttk.Checkbutton(form, text="绘制目标中心", variable=self.center_var).grid(
            row=4, column=1, sticky="w", pady=4
        )
        ttk.Label(form, text="录制输出").grid(row=5, column=0, sticky="w", pady=4)
        ttk.Entry(form, textvariable=self.record_var, width=52).grid(
            row=5, column=1, columnspan=3, sticky="we", pady=4
        )
        ttk.Button(form, text="另存…", command=self._pick_record).grid(
            row=5, column=4, sticky="e", padx=(6, 0)
        )

        form.columnconfigure(3, weight=1)

        buttons = ttk.Frame(self.root, padding=(12, 0))
        buttons.pack(fill="x")
        self.start_button = ttk.Button(
            buttons, text="启动视觉预览（可被 OBS 捕获）", command=self._start
        )
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            buttons, text="停止", command=self._stop, state="disabled"
        )
        self.stop_button.pack(side="left", padx=(8, 0))
        ttk.Button(buttons, text="反作弊声明", command=self._show_notice).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(buttons, text="打开官网", command=self._open_site).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(buttons, text="环境自检", command=self._doctor).pack(
            side="left", padx=(8, 0)
        )

        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(
            self.root, textvariable=self.status_var, style="Status.TLabel"
        ).pack(fill="x", padx=12)

        log_frame = ttk.LabelFrame(self.root, text="日志", padding=6)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(6, 12))
        self.log_text = tk.Text(log_frame, height=12, wrap="word", state="disabled")
        scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.root.bind("<Escape>", lambda _event: self._stop())

    # ---------------------------------------------------------------- helpers
    def _append_log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _queue(self, kind: str, message: str) -> None:
        self.events.put((kind, message))

    def _drain_events(self) -> None:
        try:
            for _ in range(80):
                kind, message = self.events.get_nowait()
                if kind == "log":
                    self._append_log(message)
                elif kind == "status":
                    self.status_var.set(message)
                elif kind == "error":
                    self._append_log(f"错误: {message}")
                    self.status_var.set("失败")
                    messagebox.showerror("运行失败", message)
                elif kind == "done":
                    self._append_log(message)
                    self.status_var.set("就绪")
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(100, self._drain_events)

    def _resolve(self, value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            base = self.config.source_path.parent if self.config.source_path else Path.cwd()
            path = base / path
        return str(path.resolve())

    def _collect_config(self):
        capture = {
            "source": self.source_var.get(),
            "file": self._resolve(self.file_var.get()) if self.file_var.get().strip() else "",
        }
        detector = {
            "model": self._resolve(self.model_var.get()),
            "conf": float(self.conf_var.get()),
        }
        preview = {
            "draw_center": bool(self.center_var.get()),
            "record": self._resolve(self.record_var.get()) if self.record_var.get().strip() else "",
        }
        return override_config(
            self.config, capture=capture, detector=detector, preview=preview
        )

    def _pick_file(self) -> None:
        path = filedialog.askopenfilename(
            title="选择视频或图片",
            filetypes=[
                ("视频/图片", "*.mp4 *.mkv *.avi *.mov *.jpg *.jpeg *.png *.bmp"),
                ("所有文件", "*.*"),
            ],
        )
        if path:
            self.file_var.set(path)
            self.source_var.set("file")

    def _pick_model(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 ONNX 模型",
            filetypes=[("ONNX 模型", "*.onnx"), ("所有文件", "*.*")],
        )
        if path:
            self.model_var.set(path)

    def _pick_record(self) -> None:
        path = filedialog.asksaveasfilename(
            title="保存标注视频",
            defaultextension=".mp4",
            filetypes=[("MP4 视频", "*.mp4")],
        )
        if path:
            self.record_var.set(path)

    # ---------------------------------------------------------------- actions
    def _start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            config = self._collect_config()
        except ConfigError as exc:
            messagebox.showerror("配置错误", str(exc))
            return
        self.stop_event = threading.Event()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_var.set("启动中…")
        self._append_log(messages.PREVIEW_HINT)
        self.worker = threading.Thread(
            target=self._run_worker, args=(config,), daemon=True
        )
        self.worker.start()

    def _run_worker(self, config) -> None:
        try:
            from core.capture import CaptureError
            from core.runner import run_preview
            from models.base import DetectorError

            self._queue("status", "运行中（按 q/Esc 或“停止”结束）")
            stats = run_preview(
                config,
                show_window=True,
                stop_event=self.stop_event,
                on_log=lambda message: self._queue("log", message),
            )
            self._queue(
                "done",
                f"结束：{stats.frames} 帧，{stats.detections} 个检测，"
                f"平均 {stats.avg_fps:.2f} FPS",
            )
        except (CaptureError, DetectorError, RuntimeError, OSError) as exc:
            self._queue("error", str(exc))
        except Exception as exc:  # pragma: no cover - unexpected GUI failure
            logger.exception("preview failed")
            self._queue("error", f"{type(exc).__name__}: {exc}")
        finally:
            if self.stop_event is not None:
                self.stop_event.set()

    def _stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
            self.status_var.set("停止中…")

    def _show_notice(self) -> None:
        messagebox.showinfo(messages.GUI_NOTICE_TITLE, messages.GUI_NOTICE_TEXT)
        if messagebox.askyesno(
            messages.NOTICE_TITLE,
            "是否打开《暗区突围》官方网站？\n（不会安装任何东西）",
        ):
            self._open_site()

    def _open_site(self) -> None:
        try:
            open_official_page(self.config.official_url)
        except LinkError as exc:
            messagebox.showerror("链接错误", str(exc))

    def _doctor(self) -> None:
        def work() -> None:
            try:
                from utils.doctor import collect_report

                report = collect_report(self.config)
                self._queue("log", report)
                self._queue("status", "自检完成")
            except Exception as exc:  # pragma: no cover - environment specific
                self._queue("error", f"自检失败: {exc}")

        threading.Thread(target=work, daemon=True).start()
        self.status_var.set("自检中…")

    def _on_close(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        worker = self.worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        self.root.destroy()


def main() -> int:
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"configuration error: {exc}")
        return 1
    setup_logging(config.log_level, config.log_file)
    try:
        root = tk.Tk()
    except Exception as exc:
        print(f"cannot start the GUI (tkinter/display): {exc}")
        return 1
    LockerGUI(root, config)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
