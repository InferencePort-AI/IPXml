"""Compile REPY inference programs to IPXml recipe v1. Never execute source."""
from .compiler import plugin, compile_recipe

__all__ = ["plugin", "compile_recipe"]
