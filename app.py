import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from src.predict import predict_image


class HairImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("h(AI)r image classifier")
        self.root.geometry("620x680")
        self.image_path = None
        self.preview = None

        ttk.Label(
            root,
            text="Scalp-condition image classification",
            font=("Segoe UI", 16, "bold"),
        ).pack(pady=(18, 8))
        ttk.Label(
            root,
            text="Educational image classification only — not a medical diagnosis.",
            wraplength=560,
        ).pack(pady=(0, 14))

        model_row = ttk.Frame(root)
        model_row.pack(pady=5)
        ttk.Label(model_row, text="Model:").pack(side=tk.LEFT, padx=5)
        self.model_name = tk.StringVar(value="resnet18")
        ttk.Combobox(
            model_row,
            textvariable=self.model_name,
            values=("custom_cnn", "resnet18"),
            state="readonly",
            width=18,
        ).pack(side=tk.LEFT)

        ttk.Button(root, text="Choose image", command=self.choose_image).pack(pady=8)
        self.image_label = ttk.Label(root, text="No image selected")
        self.image_label.pack(pady=8)
        ttk.Button(root, text="Predict", command=self.predict).pack(pady=8)
        self.result = ttk.Label(root, text="", font=("Segoe UI", 12))
        self.result.pack(pady=12)

    def choose_image(self):
        selected = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not selected:
            return
        self.image_path = Path(selected)
        with Image.open(self.image_path) as image:
            image.thumbnail((440, 400))
            self.preview = ImageTk.PhotoImage(image.copy())
        self.image_label.configure(image=self.preview, text="")
        self.result.configure(text="")

    def predict(self):
        if self.image_path is None:
            messagebox.showinfo("Choose an image", "Select an image before predicting.")
            return
        try:
            class_name, confidence = predict_image(
                self.image_path, model_name=self.model_name.get()
            )
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            messagebox.showerror("Could not make prediction", str(error))
            return
        self.result.configure(
            text=f"Predicted disease: {class_name}\nModel confidence: {confidence:.1%}"
        )


if __name__ == "__main__":
    application_root = tk.Tk()
    HairImageApp(application_root)
    application_root.mainloop()
