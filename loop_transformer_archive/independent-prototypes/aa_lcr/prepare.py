import unicodedata
import json,csv,urllib.request,zipfile,hashlib,random
from pathlib import Path
from transformers import AutoTokenizer
P=Path(__file__).resolve().parent;meta=json.loads((P/'dataset_metadata.json').read_text());rev=meta['sha']
for name in ['README.md','AA-LCR_Dataset.csv','extracted_text/AA-LCR_extracted-text.zip']:
 dest=P/Path(name).name
 if not dest.exists():urllib.request.urlretrieve(f'https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/{rev}/{name}',dest)
def canonical_name(n):
 try:return unicodedata.normalize('NFC',n.encode('cp437').decode('utf-8'))
 except (UnicodeEncodeError,UnicodeDecodeError):return unicodedata.normalize('NFC',n)
rows=list(csv.DictReader((P/'AA-LCR_Dataset.csv').open()));z=zipfile.ZipFile(P/'AA-LCR_extracted-text.zip');print('columns',list(rows[0]),'zip sample',z.namelist()[:4],flush=True)
tok=AutoTokenizer.from_pretrained(P.parent/'model',trust_remote_code=True,local_files_only=True);out=[]
for i,row in enumerate(rows):
 filenames=row['data_source_filenames'].split(';');texts=[]
 for f in filenames:
  candidates=[n for n in z.namelist() if canonical_name(n).endswith('/'+row['document_category']+'/'+row['document_set_id']+'/'+f)]
  assert len(candidates)==1,(f,candidates);texts.append(z.read(candidates[0]).decode('utf-8'))
 documents='\n\n'.join(f'BEGIN DOCUMENT {j+1}:\n{d}\nEND DOCUMENT {j+1}' for j,d in enumerate(texts));prompt=f'BEGIN INPUT DOCUMENTS\n\n{documents}\n\nEND INPUT DOCUMENTS\n\nAnswer the following question using the input documents provided above.\n\nSTART QUESTION\n\n{row["question"]}\nEND QUESTION\n';ids=tok.encode(prompt,add_special_tokens=False)
 out.append(dict(index=i,question_id=row.get('question_id',str(i)),prompt_tokens=len(ids),fits_65536_with_2048_generation=len(ids)+2048<=65536,question=row['question'],answer=row['answer'],document_category=row['document_category'],document_set_id=row['document_set_id'],filenames=filenames,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
(P/'length_audit.json').write_text(json.dumps(dict(revision=rev,rows=out),indent=2));print('n',len(out),'min/max',min(x['prompt_tokens'] for x in out),max(x['prompt_tokens'] for x in out),'fits',sum(x['fits_65536_with_2048_generation'] for x in out),flush=True)
