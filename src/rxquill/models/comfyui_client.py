import copy
import json
import random
import re
import time
from pathlib import Path

import requests


class ComfyUIClient:
    """Client for generating images through a local ComfyUI API workflow."""

    def __init__(
        self,
        base_url="http://127.0.0.1:8188",
        workflow_path="configs/flux2_klein_api.json",
        edit_workflow_path="configs/flux2_klein_image_edit_api.json",
        output_dir="data/generated/images",
        timeout=900,
    ):
        self.base_url = base_url.rstrip("/")
        self.workflow_path = Path(workflow_path)
        self.output_dir = Path(output_dir)
        self.timeout = timeout

        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not self.workflow_path.exists():
            raise FileNotFoundError(
                f"Workflow not found: {self.workflow_path}"
            )

        with self.workflow_path.open("r", encoding="utf-8") as file:
            self.workflow_template = json.load(file)

        self.edit_workflow_path = Path(edit_workflow_path)
        self.edit_workflow_template = None

        if self.edit_workflow_path.exists():
            with self.edit_workflow_path.open("r", encoding="utf-8") as file:
                self.edit_workflow_template = json.load(file)

    def check_connection(self):
        response = requests.get(
            f"{self.base_url}/system_stats",
            timeout=15,
        )
        response.raise_for_status()
        return response.json()

    def _build_workflow(
        self,
        prompt,
        width=1024,
        height=1024,
        seed=None,
        image_id=None,
    ):
        workflow = copy.deepcopy(self.workflow_template)

        required_nodes = ["76", "75:68", "75:69", "75:73", "9"]

        for node_id in required_nodes:
            if node_id not in workflow:
                raise ValueError(
                    f"Required workflow node missing: {node_id}"
                )

        if width < 256 or height < 256:
            raise ValueError("Image dimensions must be at least 256.")

        if width > 1536 or height > 1536:
            raise ValueError(
                "For the initial Mac test, keep dimensions at or below 1536."
            )

        if image_id is not None:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
                raise ValueError(
                    f"Invalid image ID for output filename: {image_id}"
                )

        workflow["76"]["inputs"]["value"] = prompt
        workflow["75:68"]["inputs"]["value"] = width
        workflow["75:69"]["inputs"]["value"] = height

        if seed is None:
            seed = random.randint(0, 2**53 - 1)

        workflow["75:73"]["inputs"]["noise_seed"] = int(seed)

        workflow["9"]["inputs"]["filename_prefix"] = (
            image_id if image_id else "RxQuill"
        )

        return workflow, seed

    def _submit_workflow(self, workflow):
        response = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow},
            timeout=60,
        )
        response.raise_for_status()

        result = response.json()

        if "prompt_id" not in result:
            raise RuntimeError(
                f"ComfyUI did not return a prompt_id: {result}"
            )

        return result["prompt_id"]

    def _wait_for_image(self, prompt_id):
        start_time = time.time()

        while time.time() - start_time < self.timeout:
            response = requests.get(
                f"{self.base_url}/history/{prompt_id}",
                timeout=30,
            )
            response.raise_for_status()

            history = response.json()
            job = history.get(prompt_id)

            if job:
                outputs = job.get("outputs", {})

                for output in outputs.values():
                    for image_info in output.get("images", []):
                        return image_info

                status = job.get("status", {})
                if status.get("completed") and not outputs:
                    raise RuntimeError(
                        "Workflow completed without producing an image."
                    )

            time.sleep(2)

        raise TimeoutError(
            f"Image generation timed out. Prompt ID: {prompt_id}"
        )

    def _download_image(
        self,
        image_info,
        image_id=None,
        overwrite=False,
    ):
        response = requests.get(
            f"{self.base_url}/view",
            params={
                "filename": image_info["filename"],
                "subfolder": image_info.get("subfolder", ""),
                "type": image_info.get("type", "output"),
            },
            timeout=120,
        )
        response.raise_for_status()

        extension = Path(image_info["filename"]).suffix or ".png"

        if image_id:
            filename = f"{image_id}{extension}"
        else:
            filename = f"rxquill_{int(time.time())}{extension}"

        image_path = self.output_dir / filename

        if image_path.exists() and not overwrite:
            raise FileExistsError(
                f"Generated image already exists: {image_path}"
            )

        temporary_path = image_path.with_suffix(
            image_path.suffix + ".tmp"
        )

        try:
            temporary_path.write_bytes(response.content)
            temporary_path.replace(image_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return image_path

    def _upload_source_image(self, image_path):
        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Source image not found: {image_path}"
            )

        with image_path.open("rb") as image_file:
            response = requests.post(
                f"{self.base_url}/upload/image",
                files={
                    "image": (
                        image_path.name,
                        image_file,
                        "application/octet-stream",
                    )
                },
                data={"overwrite": "true"},
                timeout=120,
            )

        response.raise_for_status()
        result = response.json()

        if "name" not in result:
            raise RuntimeError(
                f"ComfyUI image upload returned an unexpected response: {result}"
            )

        uploaded_name = result["name"]
        subfolder = result.get("subfolder", "")

        if subfolder:
            uploaded_name = f"{subfolder}/{uploaded_name}"

        return uploaded_name

    def _build_image_edit_workflow(
        self,
        prompt,
        uploaded_image_name,
        seed=None,
        image_id=None,
    ):
        if self.edit_workflow_template is None:
            raise FileNotFoundError(
                "Image-edit workflow not found or not loaded: "
                f"{self.edit_workflow_path}"
            )

        workflow = copy.deepcopy(self.edit_workflow_template)

        required_nodes = [
            "9", "76", "75:63", "75:73",
            "101", "102", "103", "104", "105", "106",
        ]

        for node_id in required_nodes:
            if node_id not in workflow:
                raise ValueError(
                    f"Required image-edit workflow node missing: {node_id}"
                )

        if not prompt or not prompt.strip():
            raise ValueError("Image-edit prompt cannot be empty.")

        if image_id is not None:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
                raise ValueError(
                    f"Invalid image ID for output filename: {image_id}"
                )

        workflow["76"]["inputs"]["value"] = prompt.strip()
        workflow["101"]["inputs"]["image"] = uploaded_image_name

        if seed is None:
            seed = random.randint(0, 2**53 - 1)

        workflow["75:73"]["inputs"]["noise_seed"] = int(seed)
        workflow["9"]["inputs"]["filename_prefix"] = (
            image_id if image_id else "RxQuill_Localized"
        )

        return workflow, seed

    def generate_from_image(
        self,
        source_image_path,
        prompt,
        seed=None,
        image_id=None,
        overwrite=False,
    ):
        if not prompt or not prompt.strip():
            raise ValueError("Image-edit prompt cannot be empty.")

        source_image_path = Path(source_image_path)

        if not source_image_path.is_file():
            raise FileNotFoundError(
                f"Source image not found: {source_image_path}"
            )

        if image_id:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
                raise ValueError(
                    f"Invalid image ID for output filename: {image_id}"
                )

            expected_path = self.output_dir / f"{image_id}.png"
            if expected_path.exists() and not overwrite:
                raise FileExistsError(
                    f"Image already exists: {expected_path}"
                )

        uploaded_image_name = self._upload_source_image(
            source_image_path
        )

        workflow, used_seed = self._build_image_edit_workflow(
            prompt=prompt,
            uploaded_image_name=uploaded_image_name,
            seed=seed,
            image_id=image_id,
        )

        prompt_id = self._submit_workflow(workflow)

        print(f"ComfyUI image-edit job submitted: {prompt_id}")
        print("Waiting for localized image...")

        image_info = self._wait_for_image(prompt_id)

        image_path = self._download_image(
            image_info=image_info,
            image_id=image_id,
            overwrite=overwrite,
        )

        return {
            "prompt_id": prompt_id,
            "seed": used_seed,
            "source_image_path": str(source_image_path),
            "uploaded_image_name": uploaded_image_name,
            "image_path": str(image_path),
            "filename": image_path.name,
            "comfyui_filename": image_info["filename"],
            "prompt": prompt.strip(),
            "operation": "image_edit",
        }

    def generate(
        self,
        prompt,
        width=1024,
        height=1024,
        seed=None,
        image_id=None,
        overwrite=False,
    ):
        if not prompt or not prompt.strip():
            raise ValueError("Image generation prompt cannot be empty.")

        if image_id:
            expected_path = self.output_dir / f"{image_id}.png"

            if expected_path.exists() and not overwrite:
                raise FileExistsError(
                    f"Image already exists: {expected_path}"
                )

        workflow, used_seed = self._build_workflow(
            prompt=prompt.strip(),
            width=width,
            height=height,
            seed=seed,
            image_id=image_id,
        )

        prompt_id = self._submit_workflow(workflow)

        print(f"ComfyUI job submitted: {prompt_id}")
        print("Waiting for image generation...")

        image_info = self._wait_for_image(prompt_id)

        image_path = self._download_image(
            image_info=image_info,
            image_id=image_id,
            overwrite=overwrite,
        )

        return {
            "prompt_id": prompt_id,
            "seed": used_seed,
            "image_path": str(image_path),
            "filename": image_path.name,
            "comfyui_filename": image_info["filename"],
            "prompt": prompt.strip(),
            "width": width,
            "height": height,
        }
