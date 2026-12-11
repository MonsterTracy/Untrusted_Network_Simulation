from setuptools import setup, find_packages

setup(
    name="werewolf",
    version="0.1",
    description="Multi-agent Theory-of-Mind reasoning in Werewolf.",
    keywords="werewolf, multi-agent, theory-of-mind",
    packages=find_packages(include=("werewolf", "werewolf.*", "scripts", "scripts.*")),
    package_data={"werewolf.tom_llm": ["assets/*.txt", "assets/*.jinja"]},
    # Source库存仍读取根模块；游戏实现由werewolf.game_runtime拥有。
    py_modules=["run_random"],
    entry_points={"console_scripts": ["uns=werewolf.cli:main"]},
    python_requires=">=3.10",
    install_requires=[
        "gymnasium",
        "numpy>=1.24,<3.0",
        "openai>=3.10.0",
        "pydantic>=2.10.4",
        "python-dotenv>=1.0.0",
        "PyYAML>=6.0.2",
        "tenacity>=9.0.0",
        "tiktoken>=0.7.0",
    ],
    extras_require={
        "llm-reasoner": ["Jinja2>=3.1,<4", "matplotlib>=3.7,<4"],
        "tom": [
            "torch>=2.0.0",
            "transformers>=4.47.1",
        ],
        "dev": [
            "httpx>=0.28,<1",
            "pytest",
        ],
        "mapper": [
            "scikit-learn>=1.4,<2.0",
        ],
    },
)
