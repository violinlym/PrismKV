import re,random
from pathlib import Path
import torch,pyarrow.parquet as pq
from transformers import AutoTokenizer
here=Path(__file__).resolve().parent
tok=AutoTokenizer.from_pretrained(here.parent/'model',trust_remote_code=True)
def articles(split):
    docs=[]
    for line in pq.read_table(here/(split+'.parquet'))['text'].to_pylist():
        line=line.strip()
        if not line:continue
        if re.fullmatch(r'= [^=].*? =',line) or not docs:docs.append([])
        docs[-1].append(line)
    return ['\n'.join(d) for d in docs]
def pack(docs):
    ids=[]
    for doc in docs:ids.extend(tok.encode(doc,add_special_tokens=False)+[tok.eos_token_id])
    return torch.tensor(ids[:len(ids)//512*512]).reshape(-1,512)
docs=articles('train');random.Random(419).shuffle(docs)
def window(doc):
    ids=tok.encode(doc,add_special_tokens=False)[:512]
    return ids
held=[i for i,d in enumerate(docs) if len(window(d))==512][:255]
cal=torch.tensor([window(docs[i]) for i in held])
train=pack([d for i,d in enumerate(docs) if i not in set(held)])
val=pack(articles('validation'))[:32]
assert cal.shape==(255,512) and val.shape==(32,512) and len(train)>8
torch.save(dict(calibration=cal,validation=val,training=train),'wiki_tokens.pt')
print('calibration, training, validation:',cal.shape,train.shape,val.shape,flush=True)
