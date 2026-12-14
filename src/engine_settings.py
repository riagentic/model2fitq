# The converter's own settings for a model, with the rotation blocks capped at
# what the engine takes. Arguments: model, output file, cap. Prints the model's
# type.
import json
import sys
from pathlib import Path

from fitq.convert.settings import for_model
from fitq.plan import resolve_model_dir

model, out, cap = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
folder = resolve_model_dir(model, headers_only=True)
doc = for_model(folder).doc
recipe = doc.get("recipe") or {}
recipe = {**recipe, "rot_in_max": min(recipe.get("rot_in_max") or cap, cap)}
out.write_text(json.dumps({**doc, "recipe": recipe}, indent=2) + "\n")
print(json.loads((folder / "config.json").read_text())["model_type"])
