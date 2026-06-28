"""
Model worker for Hunyuan3D API server.
"""
import os
import time
import uuid
import base64
import importlib
from collections import defaultdict
import trimesh
from io import BytesIO
from PIL import Image
import torch

# Apply torchvision compatibility fix before other imports
import sys
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, 'hy3dshape'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'hy3dpaint'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'hy3dpaint', 'custom_rasterizer'))

try:
    from torchvision_fix import apply_fix
    apply_fix()
except ImportError:
    print("Warning: torchvision_fix module not found, proceeding without compatibility fix")
except Exception as e:
    print(f"Warning: Failed to apply torchvision fix: {e}")

from hy3dshape import Hunyuan3DDiTFlowMatchingPipeline
from hy3dshape.rembg import BackgroundRemover
from hy3dshape.utils import logger
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
from hy3dpaint.convert_utils import create_glb_with_pbr_materials


def quick_convert_with_obj2gltf(obj_path: str, glb_path: str):
    textures = {
        'albedo': obj_path.replace('.obj', '.jpg'),
        'metallic': obj_path.replace('.obj', '_metallic.jpg'),
        'roughness': obj_path.replace('.obj', '_roughness.jpg')
        }
    create_glb_with_pbr_materials(obj_path, textures, glb_path)


def load_image_from_base64(image):
    """
    Load an image from base64 encoded string.
    
    Args:
        image (str): Base64 encoded image string
        
    Returns:
        PIL.Image: Loaded image
    """
    if image.startswith("data:") and "," in image:
        image = image.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(image)))


def normalize_generated_image(image_output):
    """
    Normalize text-to-image outputs to a single PIL image.
    """
    if isinstance(image_output, Image.Image):
        return image_output

    images = getattr(image_output, "images", None)
    if images:
        return images[0]

    if isinstance(image_output, (list, tuple)) and image_output:
        first = image_output[0]
        if isinstance(first, Image.Image):
            return first

    raise ValueError(f"Unsupported text-to-image output type: {type(image_output).__name__}")


def _extract_generation_uid(filename: str):
    prefix, sep, _ = filename.partition("_")
    if not sep:
        return None

    try:
        return str(uuid.UUID(prefix))
    except ValueError:
        return None


def cleanup_generated_models(save_dir: str, keep_latest: int = 20, protect_uids=None):
    """
    Remove old generated model artifacts while preserving logs and recent results.
    """
    if keep_latest < 0:
        return 0

    protect_uids = {str(uid) for uid in (protect_uids or set())}
    grouped_entries = defaultdict(list)

    for entry in os.scandir(save_dir):
        if not entry.is_file():
            continue
        if entry.name.lower().endswith(".log"):
            continue

        generation_uid = _extract_generation_uid(entry.name)
        if generation_uid is None:
            continue

        grouped_entries[generation_uid].append(entry)

    ordered_groups = sorted(
        grouped_entries.items(),
        key=lambda item: max(file.stat().st_mtime for file in item[1]),
        reverse=True,
    )

    deleted_files = 0
    kept_groups = 0
    for generation_uid, entries in ordered_groups:
        if generation_uid in protect_uids or kept_groups < keep_latest:
            kept_groups += 1
            continue

        for entry in entries:
            try:
                os.remove(entry.path)
                deleted_files += 1
            except PermissionError:
                logger.warning(f"Skipping locked model artifact during cleanup: {entry.path}")
            except OSError as e:
                logger.warning(f"Skipping model artifact cleanup for {entry.path}: {e}")

    return deleted_files


class ModelWorker:
    """
    Worker class for handling 3D model generation tasks.
    """
    
    def __init__(self,
                 model_path='tencent/Hunyuan3D-2.1',
                 subfolder='hunyuan3d-dit-v2-1',
                 device='cuda',
                 low_vram_mode=False,
                 worker_id=None,
                 model_semaphore=None,
                 save_dir='gradio_cache',
                 mc_algo='mc',
                 enable_flashvdm=False,
                 enable_t23d=False,
                 keep_latest_models=20,
                 compile=False):
        """
        Initialize the model worker.
        
        Args:
            model_path (str): Path to the shape generation model
            subfolder (str): Subfolder containing the model files
            device (str): Device to run the model on ('cuda' or 'cpu')
            low_vram_mode (bool): Whether to use low VRAM mode
            worker_id (str): Unique identifier for this worker
            model_semaphore: Semaphore for controlling model concurrency
            save_dir (str): Directory to save generated files
        """
        self.model_path = model_path
        self.worker_id = worker_id or str(uuid.uuid4())[:6]
        self.device = device
        self.low_vram_mode = low_vram_mode
        self.model_semaphore = model_semaphore
        self.save_dir = save_dir
        self.mc_algo = mc_algo
        self.enable_flashvdm = enable_flashvdm
        self.enable_t23d = enable_t23d
        self.keep_latest_models = keep_latest_models
        self.compile = compile
        self.t2i_worker = None
        self.t2i_error = None
        
        logger.info(f"Loading the model {model_path} on worker {self.worker_id} ...")

        # Initialize background remover
        self.rembg = BackgroundRemover()
        
        # Initialize shape generation pipeline (matching demo.py)
        self.pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path)
        if self.enable_flashvdm:
            mc_algo = 'mc' if self.device in ['cpu', 'mps'] else self.mc_algo
            self.pipeline.enable_flashvdm(mc_algo=mc_algo)
        if self.compile:
            self.pipeline.compile()
        self._load_t2i_worker()
            
        # Initialize texture generation pipeline (matching demo.py)
        max_num_view = 6  # can be 6 to 9
        resolution = 512  # can be 768 or 512
        conf = Hunyuan3DPaintConfig(max_num_view, resolution)
        conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
        conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
        conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
        self.paint_pipeline = Hunyuan3DPaintPipeline(conf)
        self._clean_save_dir()

    def _load_t2i_worker(self):
        if not self.enable_t23d:
            return

        try:
            try:
                text2image_module = importlib.import_module("hy3dgen.text2image")
                pipeline_cls = text2image_module.HunyuanDiTPipeline
                logger.info("Loading text-to-image worker from hy3dgen.text2image.")
            except ModuleNotFoundError:
                diffusers_module = importlib.import_module("diffusers")
                pipeline_cls = diffusers_module.HunyuanDiTPipeline
                logger.info("Loading text-to-image worker from diffusers.HunyuanDiTPipeline.")

            model_id = 'Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled'
            if hasattr(pipeline_cls, "from_pretrained"):
                self.t2i_worker = pipeline_cls.from_pretrained(model_id)
            else:
                self.t2i_worker = pipeline_cls(model_id)
            self.t2i_error = None
            logger.info("Text-to-image worker loaded.")
        except Exception as e:
            self.t2i_error = str(e).strip() or repr(e)
            logger.warning(f"Text-to-image worker unavailable: {e}")
            self.t2i_worker = None

    def _clean_save_dir(self):
        """
        Remove stale generated artifacts without touching active logs or locked files.
        """
        os.makedirs(self.save_dir, exist_ok=True)

        for entry in os.scandir(self.save_dir):
            path = entry.path

            if not entry.is_file():
                continue

            if entry.name.lower().endswith(".log"):
                continue

            try:
                os.remove(path)
            except PermissionError:
                logger.warning(f"Skipping locked cache file during startup: {path}")
            except OSError as e:
                logger.warning(f"Skipping cache cleanup for {path}: {e}")
            
    def get_queue_length(self):
        """
        Get the current queue length for model processing.
        
        Returns:
            int: Number of tasks in the queue
        """
        if self.model_semaphore is None:
            return 0
        else:
            return (self.model_semaphore._value if hasattr(self.model_semaphore, '_value') else 0) + \
                   (len(self.model_semaphore._waiters) if hasattr(self.model_semaphore, '_waiters') and self.model_semaphore._waiters is not None else 0)

    def get_status(self):
        """
        Get the current status of the worker.
        
        Returns:
            dict: Status information including speed and queue length
        """
        return {
            "speed": 1,
            "queue_length": self.get_queue_length(),
        }

    @torch.inference_mode()
    def generate(self, uid, params):
        """
        Generate a 3D model from the given parameters.
        
        Args:
            uid: Unique identifier for this generation task
            params (dict): Generation parameters including image and options
            
        Returns:
            tuple: (file_path, uid) - Path to generated file and task ID
        """
        start_time = time.time()
        logger.info(f"Generating 3D model for uid: {uid}")
        # Handle input image or text prompt
        image_data = params.get("image")
        prompt = params.get("prompt") or params.get("caption")

        if image_data:
            image = image_data
            image = load_image_from_base64(image)
        elif prompt:
            if self.t2i_worker is None:
                details = f" Details: {self.t2i_error}" if self.t2i_error else ""
                raise ValueError(
                    "Text-to-3D requested but text-to-image is unavailable. "
                    "Start the server with --enable_t23d and ensure the HunyuanDiT text-to-image pipeline can load."
                    f"{details}"
                )
            image = normalize_generated_image(self.t2i_worker(prompt))
        else:
            raise ValueError("No input image or prompt provided")

        remove_background = params.get("remove_background", True)
        if remove_background or image.mode == "RGB":
            image = self.rembg(image.convert("RGB"))
        else:
            image = image.convert("RGBA")

        # Generate mesh 
        try:
            mesh = self.pipeline(image=image)[0]
            logger.info("---Shape generation takes %s seconds ---" % (time.time() - start_time))
        except Exception as e:
            logger.error(f"Shape generation failed: {e}")
            raise ValueError(f"Failed to generate 3D mesh: {str(e)}")

        # Export initial mesh without texture
        
        initial_save_path = os.path.join(self.save_dir, f'{str(uid)}_initial.glb')
        mesh.export(initial_save_path)
        
        # Generate textured mesh as obj ( as in demo )
        try:
            output_mesh_path_obj = os.path.join(self.save_dir, f'{str(uid)}_texturing.obj')
            textured_path_obj = self.paint_pipeline(
                mesh_path=initial_save_path,
                image_path=image,
                output_mesh_path=output_mesh_path_obj,
                save_glb=False            
            )
            logger.info("---Texture generation takes %s seconds ---" % (time.time() - start_time))
            logger.info(f"output_mesh_path: {output_mesh_path_obj} textured_path: {textured_path_obj}")
            # Use the textured GLB as the final output
            #final_save_path = os.path.join(self.save_dir, f'{str(uid)}_textured.{file_type}')
            #os.rename(output_mesh_path, final_save_path)

            # Convert textured OBJ to GLB using obj2gltf with PBR support
            print("convert textured OBJ to GLB")
            glb_path_textured = os.path.join(self.save_dir, f'{str(uid)}_texturing.glb')
            quick_convert_with_obj2gltf(textured_path_obj, glb_path_textured)
            # now rename glb_path to uid_textured.glb
            print("done.")
            final_save_path = os.path.join(self.save_dir, f'{str(uid)}_textured.glb')
            os.rename(glb_path_textured, final_save_path)
            print(f"final_save_path: {final_save_path}")

            
        except Exception as e:
            logger.error(f"Texture generation failed: {e}")
            # Fall back to untextured mesh if texture generation fails
            final_save_path = initial_save_path
            logger.warning(f"Using untextured mesh as fallback: {final_save_path}")

        if self.low_vram_mode:
            torch.cuda.empty_cache()

        deleted_files = cleanup_generated_models(
            self.save_dir,
            keep_latest=self.keep_latest_models,
            protect_uids={uid},
        )
        if deleted_files:
            logger.info(f"Cleaned up {deleted_files} old model artifact(s).")
            
        logger.info("---Total generation takes %s seconds ---" % (time.time() - start_time))
        return final_save_path, uid 
