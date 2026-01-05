from setuptools import setup, find_packages

setup(
    name="question-paper-processor",
    version="1.0.0",
    description="Automatic question paper processing and extraction tool",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    install_requires=[
        "opencv-python>=4.5.0",
        "pytesseract>=0.3.8",
        "Pillow>=8.0.0",
        "numpy>=1.21.0",
    ],
    python_requires=">=3.7",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)