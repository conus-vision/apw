"""Local Llama-3 BPE reconstructed from the authorized GGUF vocabulary."""
import json,re,os
from pathlib import Path
import gguf
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,AddedToken,Regex
from speculative_full_model import ROOT,OUT,MODEL

def tokenizer():
 path=Path(os.environ.get('APW_ASSET_WORK',str(ROOT)))/'vram_pack/tokenizer.json'
 if path.exists():return Tokenizer.from_file(str(path))
 reader=gguf.GGUFReader(MODEL);tokens=reader.fields['tokenizer.ggml.tokens'].contents();merges=reader.fields['tokenizer.ggml.merges'].contents()
 tok=Tokenizer(models.BPE({s:i for i,s in enumerate(tokens)},[tuple(s.split(' ',1)) for s in merges],ignore_merges=True))
 pattern=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
 tok.pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern),behavior='isolated'),pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
 tok.decoder=decoders.ByteLevel();tok.add_special_tokens([AddedToken(s,normalized=False,special=True) for s in tokens if s.startswith('<|') and s.endswith('|>')])
 path.parent.mkdir(parents=True,exist_ok=True);tok.save(str(path));return tok

def choose_profile(task,requested='auto'):
 if requested!='auto':
  assert requested in ['programming','arithmetic','base'];return requested
 if re.search(r'python|javascript|typescript|\bcode\b|program|def |class |код|программ|функци|алгоритм',task,re.I):return 'programming'
 if re.search(r'calculat|solve|percent|arithmetic|math|equation|\d\s*[+*/=]|счита|вычисл|реши|арифмет|математ|процент',task,re.I):return 'arithmetic'
 return 'base'

def chat_prompt(task):return '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n'+task+'<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'

if __name__=='__main__':
 from domain_prompt_check import prompt
 tok=tokenizer();rows=json.loads((OUT/'recovery_tokens.json').read_text())['rows'];questions={q['id']:q for q in json.loads((OUT/'recovery_dataset.json').read_text())['questions']}
 for r in rows:
  got=tok.encode(prompt(questions[r['id']]),add_special_tokens=False).ids
  assert got==r['tokens'][:r['prefix_length']],(r['id'],got,r['tokens'][:r['prefix_length']])
 result=dict(status='passed',native_prefix_matches=len(rows),route_checks={q:choose_profile(q) for q in ['Write Python code','Calculate 12 * 5','Расскажи историю']})
 (OUT/'vram_tokenizer_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(result,flush=True)
