import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import ipywidgets as widgets
from IPython.display import clear_output, display

from .image_utils import (
    create_download_link,
    download_image,
    load_image,
    save_figure,
)
from .processing import (
    adaptive_threshold,
    canny_edge_detection,
    morphology,
    simple_threshold,
    sobel_edge_detection,
)


class DipProjectUI:
    def __init__(self):
        self.img = None
        self.img_rgb = None
        self.gray = None
        self.auto_url = (
            "https://upload.wikimedia.org/wikipedia/commons/4/43/Chest_Xray_PA_3-8-2010.png"
        )

        self.img_source = widgets.ToggleButtons(
            options=["Use X-Ray (Auto)", "Upload My Own"],
            description="Image:",
            button_style="info",
        )
        self.upload_widget = widgets.FileUpload(
            accept="image/*",
            multiple=False,
            description="Upload Image",
        )
        self.load_btn = widgets.Button(
            description="Load Image",
            button_style="success",
        )
        self.out = widgets.Output()

        self.thresh_slider = widgets.IntSlider(
            value=127,
            min=0,
            max=255,
            step=1,
            description="Threshold:",
            style={"description_width": "initial"},
        )
        self.thresh_btn = widgets.Button(
            description="Apply Simple Threshold",
            button_style="warning",
        )
        self.out2 = widgets.Output()

        self.block_slider = widgets.IntSlider(
            value=11,
            min=3,
            max=51,
            step=2,
            description="Block Size:",
            style={"description_width": "initial"},
        )
        self.c_slider = widgets.IntSlider(
            value=2,
            min=1,
            max=10,
            step=1,
            description="C Value:",
            style={"description_width": "initial"},
        )
        self.adapt_btn = widgets.Button(
            description="Apply Adaptive Threshold",
            button_style="warning",
        )
        self.out3 = widgets.Output()

        self.morph_type = widgets.Dropdown(
            options=["Erode", "Dilate", "Both"],
            description="Operation:",
            style={"description_width": "initial"},
        )
        self.kernel_slider = widgets.IntSlider(
            value=3,
            min=1,
            max=15,
            step=2,
            description="Kernel Size:",
            style={"description_width": "initial"},
        )
        self.morph_btn = widgets.Button(
            description="Apply Morphology",
            button_style="warning",
        )
        self.out4 = widgets.Output()

        self.sobel_k = widgets.Dropdown(
            options=[1, 3, 5, 7],
            value=3,
            description="Kernel Size:",
            style={"description_width": "initial"},
        )
        self.sobel_btn = widgets.Button(
            description="Apply Sobel",
            button_style="warning",
        )
        self.out5 = widgets.Output()

        self.canny_range = widgets.IntRangeSlider(
            value=[100, 200],
            min=0,
            max=500,
            step=10,
            description="Thresholds:",
            style={"description_width": "initial"},
        )
        self.canny_btn = widgets.Button(
            description="Apply Canny",
            button_style="warning",
        )
        self.out6 = widgets.Output()

        self.final_btn = widgets.Button(
            description="Generate Final Report & Save",
            button_style="danger",
            layout=widgets.Layout(width="300px", height="40px"),
        )
        self.out7 = widgets.Output()

        self.img_source.observe(self._toggle_upload_widget, names="value")
        self.load_btn.on_click(self.load_image)
        self.thresh_btn.on_click(self.apply_threshold)
        self.adapt_btn.on_click(self.apply_adaptive)
        self.morph_btn.on_click(self.apply_morph)
        self.sobel_btn.on_click(self.apply_sobel)
        self.canny_btn.on_click(self.apply_canny)
        self.final_btn.on_click(self.generate_final)

        self._toggle_upload_widget({"new": self.img_source.value})

    def _toggle_upload_widget(self, change) -> None:
        self.upload_widget.disabled = self.img_source.value != "Upload My Own"

    def _get_uploaded_image_path(self) -> str:
        if not self.upload_widget.value:
            raise ValueError("Please upload an image file before loading.")
        uploaded_name = list(self.upload_widget.value.keys())[0]
        content = self.upload_widget.value[uploaded_name]["content"]
        save_path = os.path.abspath("image.png")
        with open(save_path, "wb") as out_file:
            out_file.write(content)
        return save_path

    def load_image(self, _) -> None:
        with self.out:
            clear_output()
            try:
                if self.img_source.value == "Use X-Ray (Auto)":
                    image_path = download_image(self.auto_url)
                else:
                    image_path = self._get_uploaded_image_path()
                self.img = load_image(image_path)
                self.img_rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
                self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
                plt.figure(figsize=(5, 4))
                plt.imshow(self.img_rgb)
                plt.title("Loaded Image")
                plt.axis("off")
                plt.show()
                print("✅ Image loaded successfully!")
            except Exception as exc:
                print(f"Error loading image: {exc}")

    def apply_threshold(self, _) -> None:
        with self.out2:
            clear_output()
            if self.gray is None:
                print("Please load an image first.")
                return
            thresh = simple_threshold(self.gray, self.thresh_slider.value)
            plt.figure(figsize=(5, 4))
            plt.imshow(thresh, cmap="gray")
            plt.title(f"Simple Threshold (value={self.thresh_slider.value})")
            plt.axis("off")
            plt.show()

    def apply_adaptive(self, _) -> None:
        with self.out3:
            clear_output()
            if self.gray is None:
                print("Please load an image first.")
                return
            adaptive_thresh = adaptive_threshold(
                self.gray, 255, self.block_slider.value, self.c_slider.value
            )
            plt.figure(figsize=(5, 4))
            plt.imshow(adaptive_thresh, cmap="gray")
            plt.title(
                f"Adaptive Threshold (Block={self.block_slider.value}, C={self.c_slider.value})"
            )
            plt.axis("off")
            plt.show()

    def apply_morph(self, _) -> None:
        with self.out4:
            clear_output()
            if self.gray is None:
                print("Please load an image first.")
                return
            adaptive = adaptive_threshold(self.gray, 255, 11, 2)
            result_eroded = morphology(adaptive, "Erode", self.kernel_slider.value)
            result_dilated = morphology(adaptive, "Dilate", self.kernel_slider.value)
            if self.morph_type.value == "Both":
                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                axes[0].imshow(result_eroded, cmap="gray")
                axes[0].set_title("Eroded")
                axes[0].axis("off")
                axes[1].imshow(result_dilated, cmap="gray")
                axes[1].set_title("Dilated")
                axes[1].axis("off")
                plt.tight_layout()
                plt.show()
            else:
                result = result_eroded if self.morph_type.value == "Erode" else result_dilated
                plt.figure(figsize=(5, 4))
                plt.imshow(result, cmap="gray")
                plt.title(f"{self.morph_type.value} (kernel={self.kernel_slider.value})")
                plt.axis("off")
                plt.show()

    def apply_sobel(self, _) -> None:
        with self.out5:
            clear_output()
            if self.gray is None:
                print("Please load an image first.")
                return
            sobel = sobel_edge_detection(self.gray, self.sobel_k.value)
            plt.figure(figsize=(5, 4))
            plt.imshow(sobel, cmap="gray")
            plt.title(f"Sobel Edge Detection (kernel={self.sobel_k.value})")
            plt.axis("off")
            plt.show()

    def apply_canny(self, _) -> None:
        with self.out6:
            clear_output()
            if self.gray is None:
                print("Please load an image first.")
                return
            canny = canny_edge_detection(
                self.gray, self.canny_range.value[0], self.canny_range.value[1]
            )
            plt.figure(figsize=(5, 4))
            plt.imshow(canny, cmap="gray")
            plt.title(
                f"Canny (min={self.canny_range.value[0]}, max={self.canny_range.value[1]})"
            )
            plt.axis("off")
            plt.show()

    def generate_final(self, _) -> None:
        with self.out7:
            clear_output()
            if self.gray is None or self.img_rgb is None:
                print("Please load an image first.")
                return
            thresh = simple_threshold(self.gray, 127)
            adaptive = adaptive_threshold(self.gray, 255, 11, 2)
            dilated = morphology(adaptive, "Dilate", 3)
            sobel = sobel_edge_detection(self.gray, 3)
            canny = canny_edge_detection(self.gray, 100, 200)
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            titles = [
                "Original",
                "Simple Threshold",
                "Adaptive Threshold",
                "Morphology (Dilated)",
                "Sobel",
                "Canny",
            ]
            images = [
                self.img_rgb,
                thresh,
                adaptive,
                dilated,
                sobel,
                canny,
            ]
            cmaps = [None, "gray", "gray", "gray", "gray", "gray"]
            for ax, title, image, cmap in zip(axes.flatten(), titles, images, cmaps):
                ax.imshow(image, cmap=cmap)
                ax.set_title(title, fontsize=13)
                ax.axis("off")
            plt.suptitle("Edge Detection & Segmentation System", fontsize=16, fontweight="bold")
            plt.tight_layout()
            output_path = save_figure(fig, "final_output.png")
            plt.show()
            print(f"✅ Saved as {output_path}")
            create_download_link(output_path)

    def display(self) -> None:
        display(
            self.img_source,
            self.upload_widget,
            self.load_btn,
            self.out,
            self.thresh_slider,
            self.thresh_btn,
            self.out2,
            self.block_slider,
            self.c_slider,
            self.adapt_btn,
            self.out3,
            self.morph_type,
            self.kernel_slider,
            self.morph_btn,
            self.out4,
            self.sobel_k,
            self.sobel_btn,
            self.out5,
            self.canny_range,
            self.canny_btn,
            self.out6,
            self.final_btn,
            self.out7,
        )
