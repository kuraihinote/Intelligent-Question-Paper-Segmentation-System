import os
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from threading import Thread

from main import ImprovedQuestionExtractor


class QuestionPaperUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Question Paper Processor")
        self.geometry("640x360")
        self.resizable(False, False)

        self.file_path = tk.StringVar()
        self.output_folder = tk.StringVar(value="question_snippets")
        self.progress_label = tk.StringVar(value="Idle")

        self._build_layout()

    def _build_layout(self) -> None:
        padx = 10
        pady = 8

        tk.Label(self, text="Input PDF/Image:").grid(row=0, column=0, padx=padx, pady=pady, sticky="w")
        tk.Entry(self, textvariable=self.file_path, width=58).grid(
            row=0, column=1, padx=padx, pady=pady, sticky="w"
        )
        tk.Button(self, text="Browse...", command=self._browse_file).grid(
            row=0, column=2, padx=padx, pady=pady
        )

        tk.Label(self, text="Output Folder:").grid(row=1, column=0, padx=padx, pady=pady, sticky="w")
        tk.Entry(self, textvariable=self.output_folder, width=58).grid(
            row=1, column=1, padx=padx, pady=pady, sticky="w"
        )
        tk.Button(self, text="Browse...", command=self._browse_folder).grid(
            row=1, column=2, padx=padx, pady=pady
        )

        self.run_button = tk.Button(self, text="Run Extraction", command=self._run_extraction)
        self.run_button.grid(row=2, column=1, padx=padx, pady=pady, sticky="w")
        self.open_button = tk.Button(self, text="Open Output Folder", command=self._open_output_folder)
        self.open_button.grid(row=2, column=2, padx=padx, pady=pady, sticky="w")

        tk.Label(self, textvariable=self.progress_label).grid(
            row=3, column=0, padx=padx, pady=(2, 0), sticky="w"
        )
        self.progress = ttk.Progressbar(self, length=520, mode="determinate")
        self.progress.grid(row=4, column=0, columnspan=3, padx=padx, pady=(0, pady))

        self.log = tk.Text(self, height=12, width=76, state="disabled")
        self.log.grid(row=5, column=0, columnspan=3, padx=padx, pady=pady)

    def _browse_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select a PDF or image",
            filetypes=[
                ("PDF files", "*.pdf"),
                ("Image files", "*.png;*.jpg;*.jpeg;*.tiff;*.bmp"),
                ("All files", "*.*"),
            ],
        )
        if file_path:
            self.file_path.set(file_path)

    def _browse_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select output folder")
        if folder:
            self.output_folder.set(folder)

    def _log(self, message: str) -> None:
        def append() -> None:
            self.log.configure(state="normal")
            self.log.insert("end", message + "\n")
            self.log.see("end")
            self.log.configure(state="disabled")

        self.after(0, append)

    def _open_output_folder(self) -> None:
        folder = Path(self.output_folder.get().strip() or "question_snippets")
        if not folder.exists():
            messagebox.showinfo("Output folder", "The output folder does not exist yet.")
            return
        if sys.platform.startswith("win"):
            os.startfile(str(folder))
        elif sys.platform == "darwin":
            subprocess.run(["open", str(folder)], check=False)
        else:
            subprocess.run(["xdg-open", str(folder)], check=False)

    def _update_progress(self, stage: str, current: int, total: int) -> None:
        label = stage
        if stage == "convert":
            label = f"Converting pages: {current}/{total}"
        elif stage == "questions":
            label = f"Extracting questions: {current}/{total}"
        elif stage == "done":
            label = "Done"

        if total <= 0:
            if self.progress["mode"] != "indeterminate":
                self.progress.config(mode="indeterminate", maximum=100)
            self.progress.start(10)
        else:
            if self.progress["mode"] != "determinate":
                self.progress.stop()
                self.progress.config(mode="determinate", maximum=total)
            self.progress["value"] = current

        self.progress_label.set(label)

    def _run_extraction(self) -> None:
        file_path = self.file_path.get().strip()
        output_folder = self.output_folder.get().strip() or "question_snippets"

        if not file_path:
            messagebox.showwarning("Missing file", "Select a PDF or image first.")
            return

        input_path = Path(file_path)
        if not input_path.exists():
            messagebox.showerror("Invalid file", "The selected file does not exist.")
            return

        self.run_button.configure(state="disabled")
        self._update_progress("Starting", 0, 0)
        self._log(f"Processing: {input_path.name}")
        self._log(f"Output folder: {Path(output_folder).resolve()}")

        def worker() -> None:
            try:
                def progress_callback(stage: str, current: int, total: int) -> None:
                    self.after(0, lambda: self._update_progress(stage, current, total))

                extractor = ImprovedQuestionExtractor(
                    output_folder=output_folder,
                    progress_callback=progress_callback
                )
                result = extractor.process_document(str(input_path))
                if result.get("success"):
                    total = result.get("total_questions", 0)
                    self._log(f"Done. Extracted {total} questions.")
                else:
                    self._log(f"Error: {result.get('message', 'Unknown error')}")
                    self.after(0, lambda: self._update_progress("Error", 0, 0))
            except Exception as exc:
                self._log(f"Error: {exc}")
                self.after(0, lambda: self._update_progress("Error", 0, 0))
            finally:
                self.after(0, lambda: self.progress.stop())
                self.run_button.configure(state="normal")

        Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    app = QuestionPaperUI()
    app.mainloop()
