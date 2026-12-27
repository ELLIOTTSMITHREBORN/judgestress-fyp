Use Python 3 with NumPy and pandas installed. Run from the extracted directory.
python audit.py "JudgeStress-Same100-Holm-results (1).zip" pairs.jsonl
Supply the original user results ZIP separately. The script checks the logs and tables and rebuilds matched-winners.csv. In that table rows repeat across subsets by design. Column values for conditions identify original responses, not displayed letters.
The sample is adapted from LMSYS MT-Bench human judgments (majority voting, stratification and balancing).
https://huggingface.co/datasets/lmsys/mt_bench_human_judgments
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
