from pathlib import Path
import pandas as pd
root = Path.cwd() / 'ranking_project'
out = root / 'kaggle_export'
out.mkdir(parents=True, exist_ok=True)
for split in ('train', 'test'):
    df = pd.read_parquet(root / 'features' / f'{split}_base.parquet', columns=['row_id', 'search_id', 'day', 'query', 'title', 'pctr'])
    df.to_parquet(out / f'{split}_semantic_input.parquet', index=False, compression='zstd')
    print(split, len(df))
