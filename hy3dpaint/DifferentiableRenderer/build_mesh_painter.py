import os
import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import Distribution
from setuptools.errors import CompileError, LinkError


MODULE_NAME = "mesh_inpaint_processor"
HERE = Path(__file__).resolve().parent


class BuildFailed(RuntimeError):
    pass


def build_extension() -> None:
    ext = Pybind11Extension(
        MODULE_NAME,
        [str(HERE / f"{MODULE_NAME}.cpp")],
        cxx_std=11,
        extra_compile_args=["/O2", "/EHsc"] if os.name == "nt" else ["-O3", "-Wall", "-fPIC"],
    )

    dist = Distribution(
        {
            "name": MODULE_NAME,
            "ext_modules": [ext],
            "cmdclass": {"build_ext": build_ext},
        }
    )
    dist.package_dir = {}

    cmd = dist.get_command_obj("build_ext")
    cmd.build_lib = str(HERE)
    cmd.build_temp = str(HERE / "build")
    cmd.inplace = True
    dist.run_command("build_ext")


if __name__ == "__main__":
    try:
        build_extension()
        print(f"Built {MODULE_NAME} in {HERE}")
    except (BuildFailed, CompileError, LinkError, OSError) as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        if os.name == "nt":
            print(
                "If you are on Windows, run from a Developer PowerShell or ensure "
                "Visual Studio C++ Build Tools and Windows SDK are installed.",
                file=sys.stderr,
            )
        sys.exit(1)
