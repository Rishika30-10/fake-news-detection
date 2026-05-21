from setuptools import setup, find_packages

setup(
    name="fake_news_detection",
    version="1.0.0",
    description="NLP pipeline to classify news articles as REAL or FAKE",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "pandas>=2.0",
        "numpy>=1.24",
        "scikit-learn>=1.3",
        "matplotlib>=3.7",
        "seaborn>=0.12",
        "wordcloud>=1.9",
        "notebook>=7.0",
        "ipykernel>=6.0",
        "nbformat>=5.9",
    ],
    entry_points={
        "console_scripts": [
            "fakenews-train=src.train:run",
            "fakenews-predict=src.predict:main",
            "fakenews-evaluate=src.evaluate:run",
        ],
    },
)
