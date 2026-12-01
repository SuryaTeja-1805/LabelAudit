const get=id=>document.getElementById(id);
const pageSize=8;
let dataset, visible, selected, page=0, classFilter=null, decisions={}, history=[], evidenceVersion=0, dataVersion=0;
const number=new Intl.NumberFormat('en');
const pct=value=>(value*100).toFixed(1)+'%';

function node(tag,text,css){
  const el=document.createElement(tag);
  if(text!==undefined) el.textContent=text;
  if(css) el.className=css;
  return el;
}

async function api(path,options){
  const response=await fetch(path,options);
  const data=await response.json();
  if(!response.ok) throw new Error(data.error);
  return data;
}

function post(){
  return {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(decisions)};
}

function storageKey(){return 'labelaudit-review-v1-'+dataset.id;}
function store(){try{localStorage.setItem(storageKey(),JSON.stringify(decisions));}catch{}}
function isReviewed(id){return Object.hasOwn(decisions,id);}

function loadReview(){
  try{
    const saved=JSON.parse(localStorage.getItem(storageKey())||'{}');
    decisions=Object.fromEntries(Object.entries(saved??{}).filter(([id,value])=>
      /^\d+$/.test(id)&&Number(id)<dataset.rows.length&&
      (value==='keep'||value==='exclude'||(Number.isInteger(value)&&value>=0&&value<=9))));
  }
  catch{decisions={};}
  history=[];
}

function stats(){
  const m=dataset.info;
  const items=[[m.size,'Samples'],[m.flagged,'Flagged rows'],[m.exact_groups,'Exact duplicate groups'],[Object.keys(decisions).length,'Reviewed']];
  get('stats').replaceChildren(...items.map(([value,name])=>{
    const card=node('div',undefined,'stat');
    card.append(node('strong',number.format(value)),node('small',name));
    return card;
  }));
  get('undo').disabled=!history.length;
}

function histogram(){
  const counts=dataset.info.class_counts;
  get('histogram').replaceChildren(...counts.map((count,i)=>{
    const button=node('button',undefined,'bar');
    const track=node('span',undefined,'track');
    const fill=node('span',undefined,'fill');
    fill.style.height=(100*count/Math.max(...counts))+'%';
    track.append(fill);
    button.append(track,node('span',i));
    button.title=count+' rows';
    button.setAttribute('aria-label','Label '+i+' ('+count+' samples)');
    button.setAttribute('aria-pressed',String(classFilter===i));
    button.addEventListener('click',()=>{classFilter=classFilter===i?null:i;page=0;histogram();queue();});
    return button;
  }));
}

function queue(preferred){
  const query=get('search').value.trim().replace(/^#/, '');
  const flag=get('filter').value;
  visible=dataset.rows.filter(row=>{
    if(classFilter!==null&&row.label!==classFilter) return false;
    if(query&&!String(row.id).includes(query)) return false;
    if(flag==='reviewed') return isReviewed(row.id);
    if(flag==='unreviewed') return !isReviewed(row.id);
    return !flag||row.flags.includes(flag);
  });
  const pages=Math.max(1,Math.ceil(visible.length/pageSize));
  if(preferred!==undefined){
    const index=visible.findIndex(row=>row.id===preferred);
    if(index>=0) page=Math.floor(index/pageSize);
  }
  page=Math.min(pages-1, Math.max(0,page));
  const chunk=visible.slice(page*pageSize,(page+1)*pageSize);
  const chosen=chunk.find(row=>row.id===(preferred??selected?.id))||chunk[0];
  get('queue').replaceChildren(...chunk.map(row=>{
    const button=node('button',undefined,'row');
    const info=node('span',undefined);
    const edit=decisions[row.id];
    const label=Number.isInteger(edit)&&edit!==row.label ? row.label+' → '+edit : row.label;
    info.append(node('strong','#'+row.id+' · label '+label),node('small',row.flags.join(' / ')));
    button.append(info,node('span',isReviewed(row.id)?'Reviewed':row.risk.toFixed(2), 'chip'+(row.flags[0].includes('conflict')?' warning':'')));
    button.setAttribute('aria-pressed',String(chosen===row));
    button.dataset.sampleId=row.id;
    button.addEventListener('click',()=>{
      queue(row.id);
      get('queue').querySelector('[data-sample-id="'+row.id+'"]')?.focus();
    });
    return button;
  }));
  get('queue-count').textContent=number.format(visible.length)+' matching samples';
  get('page').textContent=(page+1)+' / '+pages;
  get('prev').disabled=page===0;
  get('next').disabled=page+1>=pages;
  if(!chunk.length) get('queue').append(node('p','No samples match these filters.'));
  if(chosen!==selected || !chosen) show(chosen);
  else updateDecision();
}

function tile(record,title,css){
  const fig=node('figure',undefined,'digit-tile '+css);
  const canvas=node('canvas');
  canvas.width=8;canvas.height=8;
  canvas.setAttribute('aria-label',title+' labeled '+record.label);
  const context=canvas.getContext('2d');
  const data=context.createImageData(8,8);
  for(let i=0;i<64;i++){
    const v=record.pixels[i]/16;
    data.data.set([34+212*v,39+207*v,37+200*v,255],i*4);
  }
  context.putImageData(data,0,0);
  const cap=node('figcaption');
  cap.append(node('strong',title),node('span','Dataset label '+record.label));
  fig.append(canvas,cap);
  return fig;
}

function updateDecision(){
  if(!selected)return;
  const value=decisions[selected.id];
  get('review-state').textContent=value===undefined?'Awaiting review':value==='keep'?'Original label kept':
    value==='exclude'?'Excluded from reviewed training data':'Saved label: '+value;
  get('sample-subtitle').textContent='Original label '+selected.label
    +' · '+(value==='exclude'?'Excluded': 'Reviewed label '+(Number.isInteger(value)?value:selected.label))
    +' · model suggests '+selected.suggest+' · held-out fold '+(selected.fold+1);
}

async function show(row){
  selected=row;
  get('preview-result').textContent='';
  const current=++evidenceVersion;
  get('images').replaceChildren();
  get('neighbors').replaceChildren();
  get('neighbor-details').hidden=true;
  get('neighbor-details').open=false;
  get('decision').hidden=!row;
  get('sample-title').textContent=row?'Sample #'+row.id:'Sample evidence';
  get('sample-subtitle').textContent=row?'Given label '+row.label+' · model suggests '+row.suggest+' · held-out fold '+(row.fold+1):'No samples match the current filters.';
  get('risk').textContent=row?'Review score '+row.risk.toFixed(2):'';
  get('sample-state').textContent=row?'Loading evidence…':'';
  if(!row)return;
  get('digit').value=String(row.suggest);
  updateDecision();
  const ids=[...new Set([row.id,row.peer,...row.neighbors].filter(id=>id>=0))];
  try{
    const images=await api('/api/evidence/'+dataset.id+'/'+ids.join(','));
    if(current!==evidenceVersion)return;
    get('sample-state').textContent='';
    get('images').append(tile(images[row.id],'Selected image','large'));
    if(row.peer>=0){
      const type=row.flags.some(flag=>flag.startsWith('Exact'))?'Exact duplicate':'Near duplicate';
      get('images').append(tile(images[row.peer],type+' #'+row.peer,'large'));
    }
    else if(row.neighbors.length)get('images').append(tile(images[row.neighbors[0]],'Closest CNN match #'+row.neighbors[0],'large'));
    const neighbors=row.neighbors.filter(id=>id!==(row.peer>=0?row.peer:row.neighbors[0]));
    for(const id of neighbors)get('neighbors').append(tile(images[id],'Neighbor #'+id,'small'));
    get('neighbor-details').hidden=!neighbors.length;
  }catch(error){if(current===evidenceVersion)get('sample-state').textContent=error.message;}
}

function record(value){
  if(!selected)return;
  get('preview-result').textContent='';
  history.push([selected.id,decisions[selected.id]]);
  decisions[selected.id]=value;
  store();stats();queue(selected.id);
  get('bench-note').textContent='Review changed. Evaluate again to refresh the comparison.';
  get('results').replaceChildren();
}

function open(data){
  dataset=data; selected=undefined; page=0; classFilter=null;
  get('file').closest('label').hidden=Boolean(data.demo_only);
  get('draft').hidden=Boolean(data.demo_only);
  get('search').value=''; get('filter').value='';
  loadReview(); stats(); histogram(); queue();
  get('workspace').hidden=false;
  get('dataset').textContent=data.id==='demo'
    ?'UCI handwritten digits · '+data.info.known_errors+' injected label errors · '+pct(data.info.precision50)+' precision at 50'
    :'Imported 8 × 8 digit dataset · '+number.format(data.info.size)+' samples';
  get('results').replaceChildren(node('p',data.id==='demo'
    ?'Audit ranking processed in '+number.format(data.info.milliseconds)+' ms. Average precision: '+pct(data.info.average_precision)+' combined, '+pct(data.info.baseline_average_precision)+' raw-pixel baseline.'
    :'An independent test split is available in the demo dataset.'));
  get('bench-note').textContent='Compare original and reviewed labels on the official test set.';
  get('draft-result').textContent='';
}

async function switchData(path,options){
  const version=++dataVersion;
  get('status').textContent='Auditing the dataset…';
  try{
    const result=await api(path,options);
    if(version!==dataVersion)return;
    open(result);
    get('status').textContent='';
  }catch(error){if(version===dataVersion)get('status').textContent=error.message;}
}

function confusion(values){
  const details=node('details');
  details.append(node('summary','Reviewed confusion matrix (rows actual, columns predicted)'));
  const wrap=node('div',undefined,'table-wrap');
  const table=node('table');
  const header=table.insertRow();
  for(const value of ['Digit',...Array.from({length:10},(_,i)=>i)])header.append(node('th',value));
  values.forEach((row,i)=>{
    const tr=table.insertRow();
    tr.append(node('th',i));
    row.forEach((v,j)=>tr.append(node('td',v,i===j?'diag':undefined)));
  });
  wrap.append(table);details.append(wrap);return details;
}

get('evaluate').addEventListener('click',async()=>{
  const key=dataset.id;
  const active=dataset;
  const button=get('evaluate');
  const version=JSON.stringify(decisions);
  button.disabled=true;
  get('results').textContent='Running comparison…';
  try{
    const result=await api('/api/benchmark/'+key,post());
    if(dataset!==active||JSON.stringify(decisions)!==version)return;
    const target=get('results');
    target.replaceChildren();
    if(!result.test_available){target.textContent='Reviewed training set: '+result.trained_rows+' rows retained. No independent test labels supplied.';return;}
    const cards=node('div',undefined,'result-cards');
    for(const item of result.results){
      const value=node('p',item.label);
      value.append(node('strong',(item.accuracy*100).toFixed(2)+'%'),
        node('span','Balanced '+(item.balanced_accuracy*100).toFixed(2)+'%'));
      cards.append(value);
    }
    const delta=(result.results[1].accuracy-result.results[0].accuracy)*100;
    target.append(cards,node('p',number.format(result.test_rows)+' untouched test images · '+result.applied+' edits applied.'),
      node('p',Math.abs(delta)<1e-9?'Accuracy unchanged on this test set.':
        'Accuracy change: '+(delta>0?'+':'')+delta.toFixed(2)+' percentage points.'),
      confusion(result.results[1].confusion));
    get('bench-note').textContent='Same official test partition and model settings for both runs.';
  }catch(error){if(dataset===active&&JSON.stringify(decisions)===version)get('results').textContent=error.message;}
  finally{button.disabled=false;}
});

async function download(kind,name){
  const response=await fetch('/api/'+kind+'/'+dataset.id,post());
  if(!response.ok){get('status').textContent=(await response.json()).error;return;}
  const url=URL.createObjectURL(await response.blob());
  const link=node('a');
  link.href=url; link.download=name;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
get('download').addEventListener('click',()=>download('dataset','LabelAudit-reviewed.csv').catch(e=>{get('status').textContent=e.message;}));
get('log').addEventListener('click',()=>download('log','LabelAudit-review-log.csv').catch(e=>{get('status').textContent=e.message;}));
get('draft').addEventListener('click',async()=>{
  const key=dataset.id;
  get('draft').disabled=true;
  get('draft-result').textContent='Drafting locally…';
  try{
    const result=await api('/api/draft/'+key,post());
    if(dataset.id===key)get('draft-result').textContent=(result.generated?'Review this draft before use. ':'')+result.text;
  }catch(e){if(dataset.id===key)get('draft-result').textContent=e.message;}
  finally{get('draft').disabled=false;}
});
get('keep').addEventListener('click',()=>record('keep'));
get('correct').addEventListener('click',()=>record(Number(get('digit').value)));
get('exclude').addEventListener('click',()=>record('exclude'));
get('undo').addEventListener('click',()=>{
  get('preview-result').textContent='';
  const [id,value]=history.pop();
  if(value===undefined)delete decisions[id];else decisions[id]=value;
  store();stats();queue(id);
  get('bench-note').textContent='Review changed. Evaluate again to refresh the comparison.';
  get('results').replaceChildren();
});
for(const id of ['search','filter'])get(id).addEventListener(id==='search'?'input':'change',()=>{page=0;queue();});
get('prev').addEventListener('click',()=>{page--;queue();});
get('next').addEventListener('click',()=>{page++;queue();});
get('clear-class').addEventListener('click',()=>{classFilter=null;page=0;histogram();queue();});
get('demo').addEventListener('click',()=>switchData('/api/demo'));
get('file').addEventListener('change',()=>{
  const file=get('file').files[0];
  get('file').value='';
  if(file?.size>1_000_000){get('status').textContent='Choose a CSV no larger than 1 MB.';return;}
  if(file)switchData('/api/import',{method:'POST',body:file});
});
get('digit').addEventListener('change',()=>{get('preview-result').textContent='';});
// Fit the same regularized linear head as the server. Positive ridge penalties
// allow a Cholesky solve without pivoting.
function fitPreview(rows, fold, edits){
  const size=rows[0].x.length;
  const gram=Array.from({length:size},(_,i)=>{
    const row=new Float64Array(size);
    row[i]=i===size-1?.01:1.8;
    return row;
  });
  const weights=Array.from({length:size},()=>new Float64Array(10));
  for(const {id,label,x,fold:group} of rows){
    if(group===fold||edits[id]==='exclude')continue;
    const y=Number.isInteger(edits[id])?edits[id]:label;
    for(let i=0;i<size;i++){
      weights[i][y]+=x[i];
      for(let j=0;j<=i;j++)gram[i][j]+=x[i]*x[j];
    }
  }
  for(let i=0;i<size;i++){
    for(let j=0;j<=i;j++){
      let value=gram[i][j];
      for(let k=0;k<j;k++)value-=gram[i][k]*gram[j][k];
      gram[i][j]=i===j?Math.sqrt(value):value/gram[j][j];
    }
    for(let c=0;c<10;c++){
      for(let k=0;k<i;k++)weights[i][c]-=gram[i][k]*weights[k][c];
      weights[i][c]/=gram[i][i];
    }
  }
  for(let i=size-1;i>=0;i--){
    for(let c=0;c<10;c++){
      for(let k=i+1;k<size;k++)weights[i][c]-=gram[k][i]*weights[k][c];
      weights[i][c]/=gram[i][i];
    }
  }
  return weights;
}

function previewLabel(active, selectedRow, label, edits){
  const rows=active.rows.map(row=>({...row,x:[...active.features[row.id],1]}));
  const proposed={...edits,[selectedRow.id]:label};
  const result={before:0,after:0,rows:0,gained:0,lost:0};
  function matches(row,weights){
    const values=new Float64Array(10);
    for(let i=0;i<row.x.length;i++){
      for(let c=0;c<10;c++)values[c]+=row.x[i]*weights[i][c];
    }
    return values.indexOf(Math.max(...values))===row.label;
  }
  for(const fold of new Set(rows.map(row=>row.fold))){
    if(fold===selectedRow.fold)continue;
    const before=fitPreview(rows,fold,edits);
    const after=fitPreview(rows,fold,proposed);
    for(const row of rows){
      if(row.fold!==fold)continue;
      const a=matches(row,before), b=matches(row,after);
      result.rows++;
      result.before+=Number(a);
      result.after+=Number(b);
      result.gained+=Number(!a&&b);
      result.lost+=Number(a&&!b);
    }
  }
  return result;
}

get('preview').addEventListener('click',async()=>{
  const snapshot=()=>JSON.stringify({id:selected?.id,label:Number(get('digit').value),edits:decisions});
  const body=snapshot(), active=dataset, button=get('preview'), output=get('preview-result');
  button.disabled=true;
  output.textContent='Comparing fold predictions…';
  try{
    const r=active.features ? previewLabel(active,selected,Number(get('digit').value),decisions)
      : await api('/api/preview/'+active.id,{method:'POST',headers:{'Content-Type':'application/json'},body});
    if(dataset!==active||body!==snapshot())return;
    output.textContent='Unsaved preview · '+r.before+' → '+r.after+' matches on '+r.rows+
      ' held-out review rows · '+r.gained+' gained, '+r.lost+' lost. Compared with original labels, which may be noisy.';
  }catch(error){if(dataset===active&&body===snapshot())output.textContent=error.message;}
  finally{button.disabled=false;}
});

get('run-lab').addEventListener('click',async()=>{
  const button=get('run-lab'), output=get('lab-result');
  button.disabled=true;
  output.textContent='Running repeated noise experiments…';
  try{
    const result=await api('/api/lab');
    output.replaceChildren(node('p',result.seeds.length+' fixed seeds per scenario · '+result.errors+
      ' injected errors per run · mean errors found (min–max across runs).'));
    for(const [scenario,methods] of Object.entries(result.scenarios)){
      const table=node('table'), title=node('caption',scenario);
      table.append(title);
      const header=table.insertRow();
      for(const value of ['Ranking method',...result.budgets.map(k=>'Review '+k)]){
        const cell=node('th',value);cell.scope='col';header.append(cell);
      }
      for(const [method,runs] of Object.entries(methods)){
        const row=table.insertRow(), label=node('th',method);
        label.scope='row';row.append(label);
        result.budgets.forEach((_,i)=>{
          const values=runs.map(run=>run[i]);
          const mean=values.reduce((a,b)=>a+b,0)/values.length;
          row.append(node('td',mean.toFixed(1)+' ('+Math.min(...values)+'–'+Math.max(...values)+')'));
        });
      }
      output.append(table);
    }
  }catch(error){output.textContent=error.message;}
  finally{button.disabled=false;}
});
for(let i=0;i<10;i++)get('digit').append(node('option',i));
switchData('/api/demo');
