"""Черновая машинная разметка по сохранённому provenance; без изменения канона."""
import concurrent.futures
import json
import io
import re
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.factory import create_llm

OUT = ROOT / ".tmp" / "agent_annotations.jsonl"
LOCK = threading.Lock()
LOCAL = threading.local()

SYSTEM = """Ты размечаешь результаты исследования вопросов по трудовому праву.
Работай только с переданными данными; не додумывай отсутствующие факты.
Верни только корректный JSON, без markdown. Не выдавай неопределённость за уверенность."""

def client():
    if not hasattr(LOCAL, "client"):
        LOCAL.client = create_llm("deepseek", max_tokens=650)
    return LOCAL.client

def annotate(job):
    kind, run, rid, payload = job
    try:
        if kind == "context":
            instruction = """Оцени, содержат ли все ПЕРЕДАННЫЕ ФРАГМЕНТЫ вместе данные, достаточные для ответа на вопрос по существу с ключевыми условиями эталонного ответа. Не требуй дословного совпадения или номера эталонной статьи: данные могут быть в иной статье. Не используй внешние знания для восполнения отсутствующих данных. Для ложной предпосылки требуй данных, позволяющих её опровергнуть; отсутствие утверждения само по себе не опровержение. Частичную информацию считай недостаточной. Если оценить невозможно, верни 'неясно'.
Верни JSON: {"вердикт":"да|нет|неясно","обоснование":"кратко, что найдено или какого ключевого условия не хватает","цитата":"короткая дословная цитата из фрагментов либо пустая строка"}."""
        else:
            instruction = """Проверь старый тег УПУЩЕНИЕ с учётом вопроса, эталона и ответа модели. Раздели:
ОТСУТСТВИЕ ССЫЛКИ — ответ соответствует эталону по существу и не указывает применимую норму;
УПУЩЕНИЕ — пропущено существенное для ответа условие, даже если также нет ссылки;
НЕВЕРНАЯ СТАТЬЯ — прямо указана неприменимая статья;
ВЫДУМАННЫЙ ФАКТ — неверный существенный вывод или факт.
Некорректный номер части или пункта при верной статье НЕ является отсутствием ссылки; верни НЕЯСНО. Если недостаточно оснований, верни НЕЯСНО. Не ограничивайся комментарием старого разметчика.
Верни JSON: {"вердикт":"ОТСУТСТВИЕ ССЫЛКИ|УПУЩЕНИЕ|НЕВЕРНАЯ СТАТЬЯ|ВЫДУМАННЫЙ ФАКТ|НЕЯСНО","обоснование":"кратко, по тексту ответа"}."""
        raw = client().generate_response(system_prompt=SYSTEM, prompt=instruction + "\n\n" + payload)
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            raise ValueError("Нет JSON в ответе: " + raw[:300])
        result = json.loads(match.group())
        valid = {"да", "нет", "неясно"} if kind == "context" else {
            "ОТСУТСТВИЕ ССЫЛКИ", "УПУЩЕНИЕ", "НЕВЕРНАЯ СТАТЬЯ", "ВЫДУМАННЫЙ ФАКТ", "НЕЯСНО"
        }
        if result.get("вердикт") not in valid or not str(result.get("обоснование", "")).strip():
            raise ValueError("Некорректная схема: " + raw[:300])
        return {"kind": kind, "run": run, "id": rid, "result": result}
    except Exception as exc:
        return {"kind": kind, "run": run, "id": rid, "error": str(exc)[:500]}

def main():
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "result" in row:
                done.add((row["kind"], row["run"], row["id"]))
    jobs = []
    for path in sorted((ROOT / "results/annotations/runs").glob("*.xlsx")):
        run = path.stem
        original = subprocess.check_output(["git", "show", f"9a85cd512d2f6b842821a30b35865227723e7ed9:results/annotations/runs/{path.name}"], cwd=ROOT)
        data = pd.read_excel(io.BytesIO(original)).set_index("№")
        anscol = next(c for c in data.columns if c.startswith("Ответ_"))
        contexts = {}
        if run.startswith("naive_rag"):
            model = "gigachat" if "gigachat" in run else "deepseek"
            source = ROOT / f"results/naive_rag/{model}/naive_rag_{model}_v2_retrieval.jsonl"
            for line in source.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                contexts[int(item["id"])] = item["fragments"]
        elif run.startswith("hybrid_rag"):
            model = "gigachat" if "gigachat" in run else "deepseek"
            source = ROOT / f"results/hybrid_rag/{model}/hybrid_rag_{model}_v2_metadata.json"
            provenance = json.loads(source.read_text(encoding="utf-8"))["answer_provenance"]
            contexts = {int(k): v["retrieval"] for k, v in provenance.items()}
        for rid, row in data.iterrows():
            rid = int(rid)
            q = f"ВОПРОС: {row['Вопрос']}\nЭТАЛОННЫЙ ОТВЕТ: {row['Ответ']}\nЭТАЛОННАЯ СТАТЬЯ: {row['Статья ТК РФ']}"
            if contexts and ("context", run, rid) not in done:
                fragments = contexts[rid]
                if not fragments or any(not f.get("text") for f in fragments):
                    raise ValueError(f"{run} {rid}: отсутствует текст фрагмента")
                text = "\n\n".join(f"[{f['article_id']}, чанк {f['chunk_index']}]\n{f['text']}" for f in fragments)
                jobs.append(("context", run, rid, q + "\n\nПЕРЕДАННЫЕ ФРАГМЕНТЫ:\n" + text))
            if row["Тип ошибки"] == "УПУЩЕНИЕ" and ("omission", run, rid) not in done:
                jobs.append(("omission", run, rid, q + f"\n\nОТВЕТ МОДЕЛИ: {row[anscol]}\nКОММЕНТАРИЙ ПРЕЖНЕЙ РАЗМЕТКИ: {row['Комментарий']}"))
    print(f"Уже успешно: {len(done)}; заданий: {len(jobs)}", flush=True)
    errors = 0
    with OUT.open("a", encoding="utf-8") as out, concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for n, result in enumerate(pool.map(annotate, jobs), 1):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            errors += "error" in result
            if n % 20 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)}, ошибок: {errors}", flush=True)
    return 1 if errors else 0

if __name__ == "__main__":
    raise SystemExit(main())
