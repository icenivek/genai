import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from PIL import Image, ImageTk, ImageDraw

class CompositeApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image Compositor & Masker (Scroll=Scale, [ ]=Brush Size)")
        self.geometry("1200x950")

        # --- Data ---
        self.base_img = None
        self.feature_img_original = None
        self.feature_img_scaled = None
        self.mask = None
        self.feature_pos = [200, 200]
        self.feature_scale = 1.0
        self.brush_size = 40 # Initial brush size

        # --- Layout ---
        control_frame = tk.Frame(self)
        control_frame.pack(pady=10)
        tk.Button(control_frame, text="1. Load Base", command=self.load_base).pack(side=tk.LEFT, padx=5)
        tk.Button(control_frame, text="2. Load Feature", command=self.load_feature).pack(side=tk.LEFT, padx=5)
        tk.Button(control_frame, text="Save All", command=self.save_files, fg="blue").pack(side=tk.RIGHT, padx=5)
        
        # --- 新增：顯示筆刷大小的標籤 ---
        self.brush_label_var = tk.StringVar(value=f"Brush Size: {self.brush_size}")
        tk.Label(control_frame, textvariable=self.brush_label_var, font=("Arial", 12)).pack(side=tk.RIGHT, padx=20)
        
        info_text = "L-Click Drag: Move | Mouse Wheel: Scale | R-Click Drag: Mask | [ or ]: Adjust Brush"
        tk.Label(control_frame, text=info_text, justify=tk.LEFT).pack(side=tk.LEFT, padx=20)

        self.canvas = tk.Canvas(self, bg="gray")
        self.canvas.pack(fill="both", expand=True)

        # --- Bindings ---
        self.canvas.bind("<B1-Motion>", self.drag_feature)
        self.canvas.bind("<B3-Motion>", self.draw_mask)
        self.canvas.bind("<MouseWheel>", self.scale_feature)
        # --- 新增：鍵盤綁定來調整筆刷大小 ---
        self.bind("<KeyPress-[>", self.decrease_brush)
        self.bind("<KeyPress-]>", self.increase_brush)


    def decrease_brush(self, event=None):
        self.brush_size = max(10, self.brush_size - 5)
        self.brush_label_var.set(f"Brush Size: {self.brush_size}")

    def increase_brush(self, event=None):
        self.brush_size = min(200, self.brush_size + 5)
        self.brush_label_var.set(f"Brush Size: {self.brush_size}")

    def load_base(self):
        path = filedialog.askopenfilename(title="Select Base Image")
        if not path: return
        img = Image.open(path).convert("RGBA")
        canvas_size = (1024, 1024)
        img.thumbnail(canvas_size, Image.LANCZOS)
        self.base_img = Image.new("RGBA", canvas_size, (128, 128, 128, 255))
        paste_pos = ((canvas_size[0] - img.width) // 2, (canvas_size[1] - img.height) // 2)
        self.base_img.paste(img, paste_pos)
        self.mask = Image.new("L", self.base_img.size, 0)
        self.update_canvas()

    def load_feature(self):
        path = filedialog.askopenfilename(title="Select Feature Image")
        if not path: return
        self.feature_img_original = Image.open(path).convert("RGBA")
        self.feature_scale = 1.0
        self.apply_scale()
        self.update_canvas()
        
    def apply_scale(self):
        if not self.feature_img_original: return
        w, h = self.feature_img_original.size
        new_size = (int(w * self.feature_scale), int(h * self.feature_scale))
        self.feature_img_scaled = self.feature_img_original.resize(new_size, Image.LANCZOS)

    def scale_feature(self, event):
        if not self.feature_img_original: return
        self.feature_scale *= 1.1 if event.delta > 0 else 1/1.1
        self.feature_scale = max(0.1, min(self.feature_scale, 5.0))
        self.apply_scale()
        self.update_canvas()

    def update_canvas(self, is_masking=False):
        if not self.base_img: return
        composite = self.base_img.copy()
        if self.feature_img_scaled:
            composite.paste(self.feature_img_scaled, self.feature_pos, self.feature_img_scaled)
        if is_masking and self.mask:
            mask_viz = Image.new("RGBA", self.base_img.size, (255, 0, 0, 0))
            mask_viz.putalpha(self.mask.point(lambda i: 100 if i > 0 else 0))
            composite = Image.alpha_composite(composite, mask_viz)
        self.display_img = ImageTk.PhotoImage(composite)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.display_img)

    def drag_feature(self, event):
        if not self.feature_img_scaled: return
        self.feature_pos = [event.x - self.feature_img_scaled.width // 2, event.y - self.feature_img_scaled.height // 2]
        self.update_canvas()

    def draw_mask(self, event):
        if not self.mask: return
        x, y = event.x, event.y
        # --- 使用可變的 self.brush_size ---
        draw = ImageDraw.Draw(self.mask)
        draw.ellipse([x - self.brush_size, y - self.brush_size, x + self.brush_size, y + self.brush_size], fill=255)
        self.update_canvas(is_masking=True)

    def save_files(self):
        if not self.base_img or not self.mask:
            messagebox.showerror("Error", "Please load a base image first.")
            return
        composite = self.base_img.copy()
        if self.feature_img_scaled:
            composite.paste(self.feature_img_scaled, self.feature_pos, self.feature_img_scaled)
        composite_rgb = composite.convert("RGB")
        out_dir = Path("outputs/inpaint_inputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        composite_path = out_dir / "composite_image.png"
        mask_path = out_dir / "mask_image.png"
        composite_rgb.save(str(composite_path))
        self.mask.save(str(mask_path))
        messagebox.showinfo("Success", f"Files saved!\n\nComposite: {str(composite_path)}\nMask: {str(mask_path)}")
        self.destroy()

if __name__ == "__main__":
    app = CompositeApp()
    app.mainloop()