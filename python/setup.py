"""Build hook for the cml._cml_lib CFFI extension; metadata lives in pyproject.toml."""

import os
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution


class BinaryDistribution(Distribution):
    """Force a platform-tagged wheel: the package bundles a compiled extension."""

    def has_ext_modules(self):
        return True


class BuildCFFI(build_py):
    """Compile cml._cml_lib in place before collecting package files."""

    def run(self):
        # Run by path: importing the cml package first would fail on the
        # not-yet-built _cml_lib.
        builder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cml", "build_cffi.py")
        subprocess.check_call([sys.executable, builder])
        super().run()


setup(cmdclass={"build_py": BuildCFFI}, distclass=BinaryDistribution)
