# ad-search-csv-v3

Run radius search on CSV data (ads simulation).

## Setup
```
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run examples
```
python -m ad_search_csv.scripts.run_csv_bench --method naive --nodes-csv small_data.csv --queries-csv queries_structured.csv --references-csv references.csv --out-dir out_naive_50

python -m ad_search_csv.scripts.run_csv_bench --method kdtree --auto_radius_quantile 0.02 --expand_if_empty --nodes-csv adsSim_data_nodes.csv --queries-csv queries_structured.csv --references-csv references.csv --out-dir out_kdtree

python -m ad_search_csv.scripts.run_csv_bench --method graph --k-edges 15 --max-hops 2 --auto_radius_quantile 0.02 --expand_if_empty --nodes-csv adsSim_data_nodes.csv --queries-csv queries_structured.csv --references-csv references.csv --out-dir out_graph
```