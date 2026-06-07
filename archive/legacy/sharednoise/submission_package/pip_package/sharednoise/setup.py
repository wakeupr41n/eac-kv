from setuptools import setup, find_packages
setup(
    name='sharednoise',
    version='0.1.0',
    description='Causal (Pearl L2) diagnostic for weight-sharing structure in neural networks',
    author='SharedNoise Team',
    packages=find_packages(),
    install_requires=['torch', 'numpy', 'transformers', 'scipy', 'scikit-learn'],
    python_requires='>=3.10',
)
