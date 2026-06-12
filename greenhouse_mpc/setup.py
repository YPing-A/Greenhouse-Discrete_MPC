from setuptools import setup, find_packages

setup(
    name="greenhouse-mpc",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21",
        "pandas>=1.3",
        "scipy>=1.7",
        "matplotlib>=3.4",
        "tqdm>=4.62",
        "openpyxl>=3.0",
    ],
    python_requires=">=3.10",
)
