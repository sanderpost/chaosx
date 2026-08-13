from setuptools import find_packages, setup

setup(
    name="chaosx",
    version="0.2.0",
    description="Chaotic systems simulation with PCA + LSTM",
    packages=find_packages(),
    install_requires=["numpy", "torch"],
    python_requires=">=3.8",
)
