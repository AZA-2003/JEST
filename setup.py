import sys
from setuptools import Extension, setup, find_packages

if sys.platform == "win32":
    extra_compile_args = ["/O2", "/openmp"]
    extra_link_args = ["/openmp"]
elif sys.platform == "darwin":
    # Apple Clang does not include OpenMP by default; omit -fopenmp unless libomp is configured
    extra_compile_args = ["-O2"]
else:
    extra_compile_args=["-O2", "-fopenmp"],
    extra_link_args=["-fopenmp"],

ctree_ext = Extension(
    name="JEST._CTree",
    sources=[
        "JEST/cbinder/CTree_utils.cpp",
        "JEST/cbinder/CTree.cpp",
        "JEST/cbinder/CTree_wrap.cxx",
    ],
    include_dirs=["cbinder"],
    define_macros=[
        ("Py_LIMITED_API", "0x030A0000"),
        ("PY_SSIZE_T_CLEAN", "1"),
    ],
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
    py_limited_api=True,
)
setup(
    name='JEST-Phylo',
    version='0.3.3',
    description="jplace evaluation and scoring tool",
    author='Ali Alabiad',
    author_email="ali.z03@yahoo.com",
    url="https://github.com/AZA-2003/JEST",
    packages=find_packages(exclude=['test']),
    include_package_data=True,
    package_data={
    'JEST': ['JEST/_CTree.so'],
    },
    zip_safe=False,
    install_requires=["typer"],
    entry_points={
        'console_scripts': ["JEST=JEST.JEST:app",]
                },
    ext_modules=[ctree_ext],
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
    )
