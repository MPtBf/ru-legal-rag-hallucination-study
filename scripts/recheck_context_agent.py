import concurrent.futures
import json
import io
import subprocess
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from annotate_context_agent import annotate

old = [json.loads(s) for s in (ROOT / "results/annotations/agent_annotations.jsonl").read_text(encoding="utf-8").splitlines()]
targets = [r for r in old if r["kind"] == "context" and r["result"]["вердикт"] == "неясно"]
jobs = []
for r in targets:
    run, rid = r["run"], r["id"]
    model = "gigachat" if "gigachat" in run else "deepseek"
    mode = "hybrid" if run.startswith("hybrid") else "naive"
    original = subprocess.check_output(["git", "show", f"9a85cd512d2f6b842821a30b35865227723e7ed9:results/annotations/runs/{run}.xlsx"], cwd=ROOT)
    row = pd.read_excel(io.BytesIO(original)).set_index("№").loc[rid]
    if mode == "hybrid":
        p = ROOT / f"results/hybrid_rag/{model}/hybrid_rag_{model}_v2_metadata.json"
        fragments = json.loads(p.read_text(encoding="utf8"))["answer_provenance"][str(rid)]["retrieval"]
    else:
        p = ROOT / f"results/naive_rag/{model}/naive_rag_{model}_v2_retrieval.jsonl"
        fragments = next(x["fragments"] for x in map(json.loads, p.read_text(encoding="utf8").splitlines()) if int(x["id"]) == rid)
    text = "\n\n".join(f"[{f['article_id']}, чанк {f['chunk_index']}]\n{f['text']}" for f in fragments)
    payload = f"ВОПРОС: {row['Вопрос']}\nЭТАЛОННЫЙ ОТВЕТ: {row['Ответ']}\nЭТАЛОННАЯ СТАТЬЯ: {row['Статья ТК РФ']}\n\nПЕРЕДАННЫЕ ФРАГМЕНТЫ:\n{text}"
    jobs.append(("context", run, rid, payload))
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    results = list(pool.map(annotate, jobs))
out = ROOT / ".tmp/agent_context_recheck.jsonl"
with out.open("x", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("Проверено", len(results), "ошибок", sum("error" in r for r in results))
