import argparse
import os
import shutil
from backend.workspace import workspace_manager
from backend.rag.rag_pipeline import RAGPipeline
from backend.nl2sql.ingest_tabular import ingest_tabular

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--tabular", required=True)
    args = parser.parse_args()

    workspace_manager.create(args.workspace)
    doc_dir = os.path.join(workspace_manager._path(args.workspace), "documents")
    os.makedirs(doc_dir, exist_ok=True)

    rag = RAGPipeline(args.workspace)
    for fname in os.listdir(args.docs):
        src = os.path.join(args.docs, fname)
        dst = os.path.join(doc_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
            n = rag.index_document(dst)
            print(f"Indexed {fname}: {n} chunks")

    for fname in os.listdir(args.tabular):
        path = os.path.join(args.tabular, fname)
        if os.path.isfile(path):
            summary = ingest_tabular(path, args.workspace)
            print(f"Ingested {fname}: {summary['rows']} rows")

    print(f"\nWorkspace '{args.workspace}' is ready.")

if __name__ == "__main__":
    main()
