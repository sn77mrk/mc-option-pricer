"""Build the C++ extension in place:  python setup.py build_ext --inplace"""
import sys
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

extra = ["-O3"] + (["-pthread"] if sys.platform.startswith("linux") else [])
ext = Pybind11Extension("mcpricer", ["cpp/mc.cpp", "cpp/bindings.cpp"], include_dirs=["cpp"], cxx_std=17,
                        extra_compile_args=extra, extra_link_args=["-pthread"] if sys.platform.startswith("linux") else [])
setup(name="mcpricer", version="1.0", ext_modules=[ext], cmdclass={"build_ext": build_ext})
