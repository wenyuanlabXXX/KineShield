"""
Wrapper forwarding to 04_eval_ablation.py so both scripts produce identical unified ablation metrics.
"""
import importlib

if __name__ == '__main__':
    ablation = importlib.import_module("04_eval_ablation")
    ablation.main()
