"""Copy PR #69762 GigaChat4 sources into the plugin vendor package."""
from __future__ import annotations

from pathlib import Path

PR_DIR = Path(
    r"C:\Users\Manfred Schellenberg\.gemini\antigravity\brain"
    r"\a908b8ed-87ee-4ae4-83bd-29962e56048a\scratch\ref\vllm_pr69762"
)
DST = Path(__file__).resolve().parents[1] / "vllm_looped_gigachat4" / "vendor"


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    src = PR_DIR / "vllm__model_executor__models__gigachat4.py"
    text = src.read_text(encoding="utf-8")
    text = text.replace(
        "from vllm.transformers_utils.configs.gigachat4 import GigaChat4Config",
        "from vllm_looped_gigachat4.vendor.config import GigaChat4Config",
    )
    text = text.replace(
        "from .deepseek_v2 import DeepSeekV2FusedQkvAProjLinear",
        "from vllm_looped_gigachat4.vendor._vllm_imports import DeepSeekV2FusedQkvAProjLinear",
    )
    text = text.replace(
        "from .interfaces import (",
        "from vllm_looped_gigachat4.vendor._vllm_imports import (",
    )
    text = text.replace(
        "from .utils import (",
        "from vllm_looped_gigachat4.vendor._vllm_imports import (",
    )
    old_sig = """        prefix: str,
        *,
        is_nextn: bool = False,
    ) -> None:"""
    new_sig = """        prefix: str,
        *,
        is_nextn: bool = False,
        physical_layer_idx: int | None = None,
    ) -> None:"""
    if old_sig not in text:
        raise SystemExit("DecoderLayer signature not found")
    text = text.replace(old_sig, new_sig, 1)
    old = """        config = vllm_config.model_config.hf_text_config
        layer_idx = extract_layer_index(prefix)
        self.branch_multiplier = config.branch_multiplier
        self.layer_type = (
            "full_attention" if is_nextn else config.layer_types[layer_idx]
        )"""
    new = """        config = vllm_config.model_config.hf_text_config
        layer_idx = extract_layer_index(prefix)
        if physical_layer_idx is not None:
            layer_idx = int(physical_layer_idx)
        self.physical_layer_idx = int(layer_idx)
        self.branch_multiplier = config.branch_multiplier
        self.layer_type = (
            "full_attention" if is_nextn else config.layer_types[layer_idx]
        )"""
    if old not in text:
        raise SystemExit("DecoderLayer patch site not found")
    text = text.replace(old, new, 1)
    (DST / "gigachat4.py").write_text(text, encoding="utf-8")
    cfg_src = PR_DIR / "vllm__transformers_utils__configs__gigachat4.py"
    cfg = cfg_src.read_text(encoding="utf-8")
    (DST / "config.py").write_text(cfg, encoding="utf-8")
    print("vendored", DST / "gigachat4.py")


if __name__ == "__main__":
    main()
