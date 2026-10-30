"""Build adapter code only; tests and examples remain sdist development inputs."""
from setuptools import setup
from setuptools.command.build_py import build_py


class AdapterBuild(build_py):
    def find_package_modules(self, package, package_dir):
        return [entry for entry in super().find_package_modules(package, package_dir)
                if entry[1] != "conftest" and not entry[1].startswith("test_")]


setup(cmdclass={"build_py": AdapterBuild})
