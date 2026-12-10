import sysconfig
from pathlib import Path
from setuptools import setup, find_packages, Distribution

ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
ext_filename = f"_CTree{ext_suffix}"

# Adjust "your_pkg" to your actual Python package directory name
PACKAGE_DIR = Path("JEST")
if not (PACKAGE_DIR / ext_filename).exists() and not (PACKAGE_DIR / "_CTree.so").exists():
    raise FileNotFoundError(
        f"Compiled extension not found in {PACKAGE_DIR}/. Run compile_CTree.sh first."
    )

setup(
    name='JEST-Phylo',
    #distclass=BinaryDistribution,
    python_requires=">=3.10",
    version='0.4.13',
    description="jplace evaluation and scoring tool",
    author='Ali Alabiad',
    author_email="ali.z03@yahoo.com",
    url="https://github.com/AZA-2003/JEST",
    packages=find_packages(exclude=['test']),
    include_package_data=True,
    package_data={
    'JEST': ['_CTree.so'],
    },
    zip_safe=False,
    install_requires=["typer>=0.28.0"],
    entry_points={
        'console_scripts': ["JEST=JEST.JEST:app",]
                }
)
