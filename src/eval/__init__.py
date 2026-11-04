"""Rewritten: the old src/eval modules were removed in the 2026-11 reset.

New modules: ``metrics`` (QWK, F1, ...), ``runs`` (discover finished runs), ``calibration``,
``tta_infer``. Nothing is imported here on purpose (keeps ``import src.eval.metrics`` light).
"""
