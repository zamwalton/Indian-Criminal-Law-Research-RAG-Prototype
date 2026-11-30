# Databricks notebook source

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "default")
dbutils.widgets.text("volume_path", "/Volumes/workspace/default/legal_rag")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
volume_path = dbutils.widgets.get("volume_path").rstrip("/")

import json
import re
from pyspark.sql import functions as F

for value in (catalog, schema):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Catalog and schema must be simple SQL identifiers")

silver = spark.table(f"{catalog}.{schema}.silver_documents").where(F.col("quality_status") == "ok")

def make_document_chunks(row, target_words=550):
    data = row.asDict(recursive=True)
    text = data.pop("text") or ""
    doc_type = data.get("document_type", "judgment")
    if doc_type == "statute":
        section_re = re.compile(r"(?m)^(?P<head>(?:Section\s+)?\d+[A-Z]?(?:\([^)]+\))*\.?\s+[^\n]{1,180})\s*$", re.I)
        matches = list(section_re.finditer(text))
    else:
        matches = []
    units = []
    if matches:
        if text[:matches[0].start()].strip():
            units.append(("Preamble", text[:matches[0].start()].strip()))
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            units.append((match.group("head").strip(), text[match.start():end].strip()))
    else:
        units = [(f"Paragraph {i + 1}", part.strip()) for i, part in enumerate(re.split(r"\n\s*\n", text)) if part.strip()]
    groups, current, count = [], [], 0
    for heading, body in units:
        words = len(body.split())
        if current and count + words > target_words:
            groups.append(current)
            current, count = [], 0
        current.append((heading, body))
        count += words
    if current:
        groups.append(current)
    output = []
    for index, group in enumerate(groups):
        headings = [head for head, _ in group]
        body = "\n\n".join(part for _, part in group)
        output.append({
            **data,
            "chunk_id": f"{data.get('source_document_id', 'unknown')}:{index:04d}",
            "chunk_index": index,
            "heading": " | ".join(headings),
            "section_number": headings[0] if doc_type == "statute" else "",
            "text": body,
            "word_count": len(body.split()),
            "chunker_version": "legal-units-v1",
        })
    return output

chunks_rdd = silver.rdd.flatMap(make_document_chunks)
gold = spark.createDataFrame(chunks_rdd)
gold = gold.withColumn("created_at", F.current_timestamp())
gold.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    f"{catalog}.{schema}.gold_chunks"
)

# A portable JSONL file can be downloaded and used by the local demo.
gold.coalesce(1).write.mode("overwrite").json(f"{volume_path}/gold_chunks_json")
display(gold.select("chunk_id", "document_type", "section_number", "source_url", "text").limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC Export the generated JSON part file from the Volume and convert it to JSONL
# MAGIC if needed. Audit chunk boundaries and provenance before using the local app.
