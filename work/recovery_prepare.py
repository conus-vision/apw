"""Render the frozen 30% mixed base, then tokenize frozen training splits."""
import json
from speculative_full_model import OUT
from group_mixed_render import render
from recovery_data import build,tokenize

if __name__=='__main__':
    build()
    model,info=render('protected30')
    (OUT/'recovery_base_render.json').write_text(json.dumps(info,indent=2))
    tokenize()
