"""E1722: rerun E1710's block clock after E1715/E1718 integration."""

from pathlib import Path

from research import e1710_b32_producer_block_clock as exp


ROOT = Path(__file__).resolve().parents[1]
exp.EXPECTED = "5331059b467444d6096d9f38b67cb1cf29bf87a3cb60656b3aa7f6ea36532b8b"
exp.OUTPUT = ROOT / "results/e1722_b32_post_analytic_block_clock.json"
exp.NAME = "e1722_b32_post_analytic_block_clock"
exp.kernel.cache_clear()


if __name__ == "__main__":
    exp.main()
