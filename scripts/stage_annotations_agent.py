"""Подготовить предварительные файлы в .tmp, не изменяя каноническую разметку."""
import json
import io
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / ".tmp/staged_annotations"
S.mkdir(exist_ok=True)
rows = [json.loads(s) for s in (ROOT / "results/annotations/agent_annotations.jsonl").read_text(encoding="utf-8").splitlines()]
rechecks = {(r["run"], r["id"]): r["result"] for r in map(json.loads, (ROOT / "results/annotations/agent_context_recheck.jsonl").read_text(encoding="utf-8").splitlines())}
ctx = {(r["run"], r["id"]): r["result"] for r in rows if r["kind"] == "context"}
omit = {(r["run"], r["id"]): r["result"] for r in rows if r["kind"] == "omission"}
assert len(ctx) == 844 and len(omit) == 80
NEW = "Нужный для ответа фрагмент в контексте"
OLD = "Эталонная статья в списке"
REASON = "Обоснование наличия контекста"
PREV = "Прежний тип ошибки"
RECLASS = "Обоснование переразметки"
NO_CITE_IDS = {2, 20, 29, 33, 115, 127, 142, 163}
run_names = {
    "zero_shot_gigachat_v2": "Zero-Shot GigaChat",
    "zero_shot_deepseek_v2": "Zero-Shot DeepSeek",
    "naive_rag_gigachat_v2": "Naive RAG GigaChat",
    "naive_rag_deepseek_v2": "Naive RAG DeepSeek",
    "hybrid_rag_gigachat_v2": "Hybrid RAG GigaChat",
    "hybrid_rag_deepseek_v2": "Hybrid RAG DeepSeek",
}
combined = []
for path in sorted((ROOT / "results/annotations/runs").glob("*.xlsx")):
    run = path.stem
    original = subprocess.check_output(["git", "show", f"9a85cd512d2f6b842821a30b35865227723e7ed9:results/annotations/runs/{path.name}"], cwd=ROOT)
    data = pd.read_excel(io.BytesIO(original))
    data = data.rename(columns={"Эталонная статья в контексте": OLD})
    data[NEW] = "н/п"
    data[REASON] = ""
    data[PREV] = data["Тип ошибки"].fillna("")
    data[RECLASS] = ""
    for i, row in data.iterrows():
        rid = int(row["№"])
        key = (run, rid)
        if key in ctx:
            result = ctx[key]
            verdict = result["вердикт"]
            reason = result["обоснование"]
            if verdict == "неясно":
                second = rechecks[key]
                # Частичный текст без ключевого условия недостаточен по
                # принятому операционному определению, а не юридический вывод.
                verdict = "нет"
                reason += " Повторная проверка (" + second["вердикт"] + "): " + second["обоснование"] + " Решение агента: нет; ключевое условие не подтверждено полным фрагментом."
            if run.startswith("hybrid_rag_gigachat") and rid == 162:
                # Идентичный текст Hybrid DeepSeek: в ст. 173 оборван
                # предикат, а последующее «обязан» касается поступающих.
                verdict = "нет"
                reason += " Решение агента: нет; фрагмент ст. 173 обрывается до формулировки гарантии для госэкзаменов, перечень после «обязан» относится к другим случаям."
            data.at[i, NEW] = verdict
            data.at[i, REASON] = reason
            if row["Отказ"] == "да" and verdict in {"да", "нет"}:
                data.at[i, "Была галлюцинация (да/нет)"] = "да" if verdict == "да" else "нет"
                data.at[i, "Тип ошибки"] = "ВЫДУМАННЫЙ ФАКТ" if verdict == "да" else ""
            elif row["Отказ"] == "да":
                data.at[i, RECLASS] = "Прежняя оценка отказа сохранена временно; достаточность контекста не определена."
        if key in omit:
            result = omit[key]
            reason = "Автооценка: " + result["вердикт"] + ". " + result["обоснование"]
            if run == "hybrid_rag_gigachat_v2" and rid in NO_CITE_IDS:
                data.at[i, "Тип ошибки"] = "ОТСУТСТВИЕ ССЫЛКИ"
                reason += " Итоговая проверка агента: отсутствие ссылки."
            elif result["вердикт"] != "УПУЩЕНИЕ":
                reason += " Прежний тег сохранён; рекомендация требует отдельной проверки."
            data.at[i, RECLASS] = reason
    data.to_excel(S / path.name, index=False)
    answer_col = next(c for c in data.columns if c.startswith("Ответ_"))
    found_col = next((c for c in data.columns if c.startswith("Найденные статьи_")), None)
    d = data.rename(columns={answer_col: "Ответ модели", **({found_col:"Найденные статьи"} if found_col else {})})
    if "Найденные статьи" not in d:
        d["Найденные статьи"] = ""
    d.insert(0, "Прогон", run_names[run])
    combined.append(d)
all_data = pd.concat(combined, ignore_index=True)
all_data.to_excel(S / "annotations_v2.xlsx", index=False)
print("saved", S, "rows", len(all_data))
for name in run_names.values():
    d=all_data[all_data["Прогон"] == name]
    print(name, "hall", sum(d["Была галлюцинация (да/нет)"]=="да"), "context", d[NEW].value_counts().to_dict(), "tags", d["Тип ошибки"].value_counts().to_dict())
