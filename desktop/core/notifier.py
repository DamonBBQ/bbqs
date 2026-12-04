"""Tkinter dialogs with a console fallback for headless runs."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _show(title: str, message: str, kind: str) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception:
        print(f"[{title}] {message}")
        return
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        getattr(messagebox, kind)(title, message)
        root.destroy()
    except Exception:
        print(f"[{title}] {message}")


def show_notice(title: str, message: str, kind: str = "showwarning") -> None:
    """Show a one-button dialog (``showinfo``/``showwarning``/``showerror``)."""
    _show(title, message, kind)


def ask_confirm(title: str, message: str) -> bool:
    """Return the user's choice; headless runs default to ``False``."""
    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception:
        print(f"[{title}] {message}\n(no display: answering 'no')")
        return False
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        answer = messagebox.askyesno(title, message)
        root.destroy()
        return bool(answer)
    except Exception:
        print(f"[{title}] {message}\n(no display: answering 'no')")
        return False
