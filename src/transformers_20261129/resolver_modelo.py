"""Busca una revisión con pesos para cada candidato y la deja anotada."""
import json
from huggingface_hub import list_repo_commits, list_repo_files
out = {}
for repo in ["PlanTL-GOB-ES/roberta-base-bne", "bertin-project/bertin-roberta-base-spanish", "FacebookAI/xlm-roberta-base", "dccuchile/bert-base-spanish-wwm-uncased"]:
    try:
        commits = list_repo_commits(repo)
        found = None
        for c in commits[:40]:
            files = list_repo_files(repo, revision=c.commit_id)
            if any(f.endswith((".safetensors", "pytorch_model.bin")) for f in files) and any(f in files for f in ("tokenizer.json", "vocab.json", "vocab.txt", "sentencepiece.bpe.model")):
                found = {"revision": c.commit_id, "fecha": str(c.created_at), "titulo": c.title, "archivos": files}
                break
        out[repo] = found or {"error": "sin revisión con pesos", "commits": len(commits)}
    except Exception as e:
        out[repo] = {"error": repr(e)[:300]}
    print(repo, json.dumps(out[repo], default=str)[:400], flush=True)
open("resultados/logs_20261129/resolver.json", "w").write(json.dumps(out, indent=2, default=str))
print("FIN")
