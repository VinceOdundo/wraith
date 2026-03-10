"""
setup.py for Wraith — Adversarial NLP Pipeline.
"""

from setuptools import setup, find_packages

setup(
    name="wraith-nlp",
    version="1.0.0",
    description="Adversarial NLP pipeline that transforms AI-generated text into undetectable, human-quality writing.",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="VinceOdundo",
    url="https://github.com/VinceOdundo/wraith",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "spacy>=3.5,<4.0",
        "transformers>=4.30,<5.0",
        "sentence-transformers>=2.2,<3.0",
        "torch>=2.0",
        "numpy>=1.24",
    ],
    entry_points={
        "console_scripts": [
            "humanizer=humanizer.main:main",
        ],
    },
)
