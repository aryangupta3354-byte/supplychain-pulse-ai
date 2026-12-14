"""Restore the compressed project notebook for Jupyter/Colab."""
import gzip
from pathlib import Path

source = Path(__file__).with_name("01_Data_Audit_EDA.ipynb.gz")
target = source.with_suffix("")  # removes .gz, preserves .ipynb

with gzip.open(source, "rb") as compressed, target.open("wb") as restored:
    restored.write(compressed.read())

print(f"Notebook restored to: {target}")
