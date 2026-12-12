#!/usr/bin/env python

from setuptools import find_packages, setup

setup(
    name="beer_packaging_recognition",
    version="0.1.0",
    description="Classify beer packaging (bottle, can, glass) vs. not beer with a fine-tuned ResNet-50",
    author="Péter Sorosánszki",
    url="https://github.com/Sodi22/12528706_object-recogniton-for-beers",
    install_requires=["lightning", "hydra-core"],
    packages=find_packages(),
    entry_points={
        "console_scripts": [
            "train_command = src.train:main",
            "eval_command = src.eval:main",
        ]
    },
)
