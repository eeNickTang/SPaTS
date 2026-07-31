from setuptools import setup, find_packages

DEPENDENCIES = [
    'torch==2.8.0',
    'torchvision==0.23.0',
    'transformers==4.57.6',
    'trl==0.27.1',
    'accelerate>=1.2.1',
    'deepspeed==0.16.7',
    'datasets>=3.2.0',
    'wandb>=0.19.1',
    'qwen_vl_utils',
    'numpy',
    'pandas',
    'pillow',
    'opencv-python',
    'pycocotools',
    'shapely',
    'bezier',
    'editdistance',
    'matplotlib',
    'rapidfuzz',
    'requests',
    'tqdm',
]

setup(
    name='SPaTS',
    version='0.0.1',
    author="Rui Tang",
    author_email="eeruitang@gmail.com",
    description="Python setup for SPaTS project.",
    license="MIT",
    long_description=open('README.md', encoding='utf-8').read(),
    long_description_content_type="text/markdown",
    package_dir={"": "src"},
    packages=find_packages("src"),
    install_requires=DEPENDENCIES,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.11',
)