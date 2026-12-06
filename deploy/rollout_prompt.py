"""The operator's side of deploy/deploy_sphere.py: the r key, and the label asked after a rollout.

    KeyReader     single key presses from the terminal the script runs in, without
                  Enter. Only that terminal: an r typed in another window cannot
                  start or stop the arm.
    ask_label     a small always-on-top window after a rollout:

                      s      success
                      f      failure
                      t      type a note (Esc leaves the note field)
                      Enter  save and close

                  Enter with nothing marked saves the rollout unlabelled. Without
                  a display it asks the same in the terminal.
    save_review   merges {"outcome", "notes"} into rollout.json under "review",
                  the key deploy/rollout_review.py reads and writes, so a label
                  given here shows up there and can be changed there.

    python -m deploy.rollout_prompt        # try the window; prints what it would save
"""

from __future__ import annotations

import json
import os
import select
import sys
import tempfile
from pathlib import Path

OUTCOME_KEYS = {"s": "success", "f": "fail"}
SHOWN = {"success": ("SUCCESS", "#2e9e44"), "fail": ("FAILURE", "#c9382c"), None: ("not labelled", "#555555")}


class KeyReader:
    """Key presses from a terminal, one character at a time. Ctrl+C still interrupts.

    With a stream that is not a terminal (a pipe, a test) it is disabled:
    poll() returns "" and wait() returns None.
    """

    def __init__(self, stream=None):
        stream = sys.stdin if stream is None else stream
        try:
            self._fd = stream.fileno() if stream.isatty() else None
        except (AttributeError, OSError, ValueError):
            self._fd = None
        self._saved = None

    @property
    def enabled(self) -> bool:
        return self._fd is not None

    def __enter__(self):
        if self.enabled:
            import termios
            import tty

            try:
                self._saved = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
            except termios.error:
                self._fd = None
        return self

    def __exit__(self, *exc):
        self.restore()

    def restore(self):
        if self._saved is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._saved = None

    def poll(self) -> str:
        """The keys pressed since the last call, lower-cased; never blocks."""
        out = ""
        while self.enabled and select.select([self._fd], [], [], 0)[0]:
            data = os.read(self._fd, 64)
            if not data:
                break
            out += data.decode(errors="ignore")
        return out.lower()

    def wait(self, accept: str | None = None) -> str | None:
        """Block for the next key (one of `accept`, when given)."""
        while self.enabled:
            select.select([self._fd], [], [])
            for ch in self.poll():
                if accept is None or ch in accept:
                    return ch
        return None

    def flush(self):
        """Forget keys typed ahead, so an r pressed during a home does not start the next rollout."""
        if self.enabled:
            import termios

            termios.tcflush(self._fd, termios.TCIFLUSH)


def save_review(path, outcome: str | None, notes: str = "") -> dict:
    """Merge the label into the JSON at `path` (created if missing), atomically."""
    path = Path(path)
    meta = json.loads(path.read_text()) if path.is_file() else {}
    meta["review"] = {"outcome": outcome, "notes": notes}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".rollout.", suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return meta["review"]


class LabelDialog:
    """The label window. result is (outcome, notes) once it has closed."""

    def __init__(self, name: str = "", ended: str = ""):
        import tkinter as tk

        self.outcome = None
        self.result = None
        self.root = root = tk.Tk()
        root.title("Rollout label")
        root.attributes("-topmost", True)
        root.configure(padx=18, pady=14)
        root.protocol("WM_DELETE_WINDOW", self.save)
        if name:
            tk.Label(root, text=name, font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        if ended:
            tk.Label(root, text=f"ended: {ended}", fg="#555555", wraplength=520, justify="left").pack(anchor="w")
        self.banner = tk.Label(root, font=("TkDefaultFont", 26, "bold"), fg="white", width=18, pady=10)
        self.banner.pack(fill="x", pady=(10, 10))
        tk.Label(root, text="note (optional)").pack(anchor="w")
        self.entry = tk.Entry(root, font=("TkDefaultFont", 13), width=44)
        self.entry.pack(fill="x")
        tk.Label(root, fg="#555555", pady=8,
                 text="s success    f failure    t type a note (Esc leaves it)    Enter save").pack(anchor="w")
        root.bind("<Key>", self._key)
        root.bind("<Return>", lambda e: self.save())
        root.bind("<KP_Enter>", lambda e: self.save())
        self.entry.bind("<Escape>", lambda e: root.focus_set())
        self._show()
        root.update_idletasks()
        x = (root.winfo_screenwidth() - root.winfo_reqwidth()) // 2
        y = (root.winfo_screenheight() - root.winfo_reqheight()) // 3
        root.geometry(f"+{x}+{y}")
        root.lift()
        root.after(50, root.focus_force)      # after it is mapped, or the window manager ignores it

    def _show(self):
        text, colour = SHOWN[self.outcome]
        self.banner.configure(text=text, bg=colour)

    def _key(self, event):
        if self.root.focus_get() is self.entry:     # typing the note: s / f / t are text
            return None
        ch = (event.char or "").lower()
        if ch in OUTCOME_KEYS:
            self.outcome = OUTCOME_KEYS[ch]
            self._show()
        elif ch == "t":
            self.entry.focus_set()
            self.entry.icursor("end")
        return "break"

    def save(self):
        self.result = (self.outcome, self.entry.get().strip())
        self.root.destroy()

    def run(self):
        self.root.mainloop()
        return self.result


def ask_label_terminal(keys: KeyReader | None, name: str = "", ended: str = ""):
    """The same question without a window."""
    outcome, notes = None, ""
    print(f"label {name}: s success, f failure, t note, Enter save")
    while keys is not None and keys.enabled:
        ch = keys.wait("sft\n\r")
        if ch in OUTCOME_KEYS:
            outcome = OUTCOME_KEYS[ch]
            print(f"  {SHOWN[outcome][0]}")
        elif ch == "t":
            keys.restore()
            try:
                notes = input("  note: ").strip()
            finally:
                keys.__enter__()
        else:
            break
    return outcome, notes


def ask_label(name: str = "", ended: str = "", keys: KeyReader | None = None):
    """(outcome, notes) from the operator: outcome is "success", "fail" or None."""
    try:
        dialog = LabelDialog(name, ended)
    except Exception as e:      # no tkinter, or no display (tkinter.TclError)
        print(f"(no label window: {type(e).__name__}: {e})")
        return ask_label_terminal(keys, name, ended)
    result = dialog.run()
    return result if result is not None else (None, "")


if __name__ == "__main__":
    print(ask_label("example_rollout_001", "reset by user"))
