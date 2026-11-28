from setuptools import setup
from setuptools.command.build_py import build_py

INTERNAL = {"Dstack"}  # work in progress, kept out of the package


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        return [m for m in super().find_package_modules(package, package_dir) if m[1] not in INTERNAL]


setup(cmdclass={"build_py": BuildPy})
