from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Load local JSONL files through the installed ms-swift preprocessor.")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()

    from swift.dataset import DatasetLoader, DatasetSyntax

    result = []
    for path in args.paths:
        resolved = str(path.resolve())
        syntax = DatasetSyntax.parse(resolved)
        meta = syntax.get_dataset_meta(use_hf=False)
        dataset = DatasetLoader(num_proc=1, strict=True, load_from_cache_file=False).load(
            syntax,
            meta,
            use_hf=False,
        )
        result.append({"path": resolved, "rows": len(dataset), "columns": dataset.column_names})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
